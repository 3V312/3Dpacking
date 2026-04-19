import numpy as np
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.sampling.rnd import Sampling
from Pack_ExtremPoint.Extrempoint_core import Extrempoint_core


class ValidItemSampling(Sampling):
    def _do(self, problem, n_samples, **kwargs):
        X = np.zeros((n_samples, problem.n_var), dtype=int)

        for i in range(n_samples):
            # 第一部分：货物编码（50个基因，1-5）
            base_items = [4, 5, 1, 2, 3]  # 固定的前5个基因
            remaining = np.random.randint(1, 6, size=45)
            final_items = np.concatenate([np.array(base_items), remaining])
            np.random.shuffle(final_items)
            X[i, :50] = final_items
            
            # 第二部分：车辆编码（10个基因，1-2）
            X[i, 50:] = np.random.randint(1, 3, 10)

        return X


def _repair_gene(ga_coding):
    ga_coding = ga_coding.copy()
    # 只修复货物编码部分（前50个基因）
    items_part = ga_coding[:50]
    unique_items = set(items_part)
    missing_items = set(range(1, 6)) - unique_items

    if not missing_items:
        return ga_coding

    items_list = items_part.tolist()
    for item in missing_items:
        idx = np.random.randint(0, len(items_list))
        items_list[idx] = item
    ga_coding[:50] = items_list

    return np.array(ga_coding, dtype=int)


class PackingProblem(ElementwiseProblem):
    def __init__(self, mode="min_cost", fixed_model=None, **kwargs):
        self.mode = mode
        self.fixed_model = fixed_model
        self.total_items_count = 60

        if self.mode == "fixed":
            n_var = 60
            xl = np.ones(60, dtype=int)
            xu = np.full(60, 5, dtype=int)
        else:
            n_var = 60  # 50+10=60
            xl = np.array([1] * 50 + [1] * 10)
            xu = np.array([5] * 50 + [2] * 10)

        super().__init__(n_var=n_var, n_obj=1, n_constr=0, xl=xl, xu=xu, **kwargs)

    def _evaluate(self, x, out, *args, **kwargs):
        # 第一部分：货物编码（前50个基因）
        ga_coding = _repair_gene(x[:50].astype(int))

        if self.mode == "fixed":
            ga_truck_sequence = np.full(15, self.fixed_model, dtype=int)
        else:
            # 第二部分：车辆编码（后10个基因），循环使用作为序列
            truck_codes = x[50:].astype(int)
            ga_truck_sequence = np.tile(truck_codes, (15 // len(truck_codes)) + 1)[:15]

        result = Extrempoint_core(ga_coding, ga_truck_sequence, min_area=20, return_details=False)

        if not result:
            f1 = 50000.0 if self.mode == "min_cost" else 50.0
            f2 = 0.0
        else:
            total_trucks = float(result.get("total_trucks", 15))
            total_cost = float(result.get("total_cost", 15000))

            min_vol_util = result.get("min_vol_util", 1.0)
            avg_vol_util = result.get("avg_vol_util", 1.0)
            low_util_penalty = 0.0
            if min_vol_util < 0.5:
                low_util_penalty += (0.5 - min_vol_util) * 10.0

            if self.mode == "fixed":
                # fixed模式：强分层适应度（大幅增强内部梯度）
                vol_utils = [r[2] for r in result.get("history", [])]
                if vol_utils:
                    utilization_variance = np.var(vol_utils)
                    min_util = min(vol_utils)
                    avg_util = np.mean(vol_utils)
                    
                    # 强化版分层适应度：
                    # 第1层：车辆数（权重100，确保绝对优先）
                    # 第2层：平均利用率（权重50，鼓励整体装得满）
                    # 第3层：方差（权重30，鼓励均衡装载）
                    # 第4层：最小利用率（权重20，避免极端空车）
                    f1 = (total_trucks * 100.0 + 
                          (1 - avg_util) * 50.0 +
                          utilization_variance * 30.0 +
                          (1 - min_util) * 20.0)
                else:
                    f1 = total_trucks * 100.0

            elif self.mode == "min_trucks":
                # min_trucks模式：纯粹最小化车辆数
                f1 = total_trucks

            else:
                # min_cost模式：单目标优化，最小化成本 + 利用率惩罚
                f1 = total_cost
                f1 += (1 - avg_vol_util) * 1000.0

        out["F"] = np.array([f1], dtype=float)

    def get_detailed_result(self, x):
        items = x[:50].astype(int)
        if self.mode == "fixed":
            trucks = np.full(15, self.fixed_model)
        else:
            # 循环使用车辆编码作为序列
            truck_codes = x[50:].astype(int)
            trucks = np.tile(truck_codes, (15 // len(truck_codes)) + 1)[:15]
        return Extrempoint_core(items, trucks, min_area=20, return_details=True)
