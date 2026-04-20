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
            
            # 第二部分：车辆编码（10个基因，1-2）
            X[i, 50:] = np.random.randint(1, 3, 10)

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

    # 2. 【简化】强制修正车辆编码部分（后10个基因，范围1-2）
    # 即使变异算子已经处理，这里加一层 clip 作为最终保险，开销极小
    truck_part = ga_coding[50:]
    truck_part = np.clip(truck_part, 1, 2)
    ga_coding[50:] = truck_part

    return ga_coding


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
        # 对完整基因进行修复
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

    def get_detailed_result(self, x):
        repaired_x = _repair_gene(x)
        items = repaired_x[:50]
        
        if self.mode == "fixed":
            trucks = np.full(15, self.fixed_model)
        else:
            truck_codes = repaired_x[50:]
            trucks = np.tile(truck_codes, (15 // len(truck_codes)) + 1)[:15]
            
        return Extrempoint_core(items, trucks, min_area=20, return_details=True)
