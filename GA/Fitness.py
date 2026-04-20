import numpy as np
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.sampling.rnd import Sampling
from Pack_ExtremPoint.Extrempoint_core import Extrempoint_core


class ValidItemSampling(Sampling):
    def _do(self, problem, n_samples, **kwargs):
        X = np.zeros((n_samples, problem.n_var), dtype=int)

        for i in range(n_samples):
            # 第一部分：货物编码（50个基因，1-5）—— 完全随机生成
            X[i, :50] = np.random.randint(1, 6, size=50)
            
            # 第二部分：车辆编码（后24个基因，1-16）
            X[i, 50:] = np.random.randint(1, 17, 24)

        return X


def _repair_gene(ga_coding):
    ga_coding = ga_coding.copy().astype(int)
    
    # 1. 修复货物编码部分（前50个基因，确保种类齐全）
    items_part = ga_coding[:50]
    unique_items = set(items_part)
    missing_items = set(range(1, 6)) - unique_items

    if missing_items:
        items_list = items_part.tolist()
        for item in missing_items:
            idx = np.random.randint(0, len(items_list))
            items_list[idx] = item
        ga_coding[:50] = items_list

    # 2. 【简化】强制修正车辆编码部分（后24个基因，范围1-16）
    # 即使变异算子已经处理，这里加一层 clip 作为最终保险，开销极小
    truck_part = ga_coding[50:]
    truck_part = np.clip(truck_part, 1, 16)
    ga_coding[50:] = truck_part

    return ga_coding


class PackingProblem(ElementwiseProblem):
    def __init__(self, mode="min_cost", fixed_model=None, **kwargs):
        self.mode = mode
        self.fixed_model = fixed_model
        self.total_items_count = 60

        if self.mode == "fixed":
            n_var = 74
            xl = np.ones(74, dtype=int)
            xu = np.full(74, 5, dtype=int)
        else:
            n_var = 74  # 50+24=74
            xl = np.array([1] * 50 + [1] * 24)
            xu = np.array([5] * 50 + [16] * 24)

        # 【新增】根据模式设置目标数
        n_obj = 2 if mode == "multi_obj" else 1
        
        super().__init__(n_var=n_var, n_obj=n_obj, n_constr=0, xl=xl, xu=xu, **kwargs)

    def _evaluate(self, x, out, *args, **kwargs):
        # 【关键】双目标分支
        if self.mode == "multi_obj":
            return self._evaluate_multi(x, out)
        
        # === 原有单目标逻辑(完全不改动) ===
        repaired_x = _repair_gene(x)
        
        ga_coding = repaired_x[:50]

        if self.mode == "fixed":
            ga_truck_sequence = np.full(15, self.fixed_model, dtype=int)
        else:
            truck_codes = repaired_x[50:]
            ga_truck_sequence = np.tile(truck_codes, (15 // len(truck_codes)) + 1)[:15]

        result = Extrempoint_core(ga_coding, ga_truck_sequence, min_area=20, return_details=False)

        if not result:
            f1 = 50000.0 if self.mode == "min_cost" else 50.0
        else:
            total_trucks = float(result.get("total_trucks", 15))
            total_cost = float(result.get("total_cost", 15000))

            if self.mode == "fixed" or self.mode == "min_trucks":
                f1 = total_trucks
            else:
                f1 = total_cost

        out["F"] = np.array([f1], dtype=float)
    
    def _evaluate_multi(self, x, out):
        """【修复】双目标评估逻辑：返回平均利用率"""
        repaired_x = _repair_gene(x)
        ga_coding = repaired_x[:50]
        
        # 使用固定车型
        ga_truck_sequence = np.full(15, self.fixed_model, dtype=int)
        
        # 【关键】限制最多5辆车
        result = Extrempoint_core(
            ga_coding, 
            ga_truck_sequence, 
            min_area=20, 
            return_details=True,
            max_trucks=5
        )
        
        if not result:
            out["F"] = np.array([0.0, 0.0])
            return
        
        history = result.get("history", [])
        if not history:
            out["F"] = np.array([0.0, 0.0])
            return
        
        # 【关键修复】只考虑前5辆车
        first_5_trucks = history[:5]
        
        # 【核心修改】计算所有车辆的平均利用率（而非挑选最优一辆）
        used_trucks = [rec for rec in first_5_trucks if rec[2] > 0]  # 体积利用率>0
        if not used_trucks:
            out["F"] = np.array([0.0, 0.0])
            return
        
        # 计算平均体积利用率和平均重量利用率
        avg_vol_util = np.mean([rec[2] for rec in used_trucks])
        avg_weight_util = np.mean([rec[3] for rec in used_trucks])
        
        # 【关键】NSGA-II 是最小化，取负值实现最大化
        out["F"] = np.array([-avg_vol_util, -avg_weight_util])

    def get_detailed_result(self, x):
        repaired_x = _repair_gene(x)
        items = repaired_x[:50]
        
        if self.mode == "fixed":
            trucks = np.full(15, self.fixed_model)
        else:
            truck_codes = repaired_x[50:]
            trucks = np.tile(truck_codes, (15 // len(truck_codes)) + 1)[:15]
            
        return Extrempoint_core(items, trucks, min_area=20, return_details=True)
    
    def get_best_truck_result(self, x):
        """【新增】只返回综合得分最高的那辆车的详细信息（用于双目标模式）"""
        repaired_x = _repair_gene(x)
        ga_coding = repaired_x[:50]
        
        # 使用固定车型
        ga_truck_sequence = np.full(15, self.fixed_model, dtype=int)
        
        # 限制最多5辆车
        result = Extrempoint_core(
            ga_coding, 
            ga_truck_sequence, 
            min_area=20, 
            return_details=True,
            max_trucks=5
        )
        
        if not result:
            return None
        
        history = result.get("history", [])
        if not history:
            return None
        
        # 找到综合得分最高的一辆车 (体积利用率 + 重量利用率)
        best_idx = None
        best_score = -1
        for i, rec in enumerate(history[:5]):
            score = rec[2] + rec[3]
            if score > best_score:
                best_score = score
                best_idx = i
        
        if best_idx is None:
            return None
        
        # 【关键】只保留最优那辆车的数据
        best_truck_id = history[best_idx][0]
        packed_items = result.get("packed_items", [])
        
        # 过滤出只属于最优车辆的货物
        best_truck_items = [item for item in packed_items if item["truck_id"] == best_truck_id]
        
        # 构造只包含最优车辆的结果
        single_truck_result = {
            "total_trucks": 1,
            "total_cost": result.get("total_cost", 0),
            "min_vol_util": history[best_idx][2],
            "avg_vol_util": history[best_idx][2],
            "history": [history[best_idx]],  # 只保留最优车辆的记录
            "packed_items": best_truck_items
        }
        
        return single_truck_result
