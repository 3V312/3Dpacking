import numpy as np
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.sampling.rnd import Sampling
from Pack_ExtremPoint.Extrempoint_core import Extrempoint_core


class ValidItemSampling(Sampling):
    def _do(self, problem, n_samples, **kwargs):
        X = np.zeros((n_samples, problem.n_var), dtype=int)

        for i in range(n_samples):
            base_items = [1, 2, 3, 4, 5]
            remaining = np.random.randint(1, 6, size=55)
            final_items = np.concatenate([np.array(base_items), remaining])
            np.random.shuffle(final_items)

            X[i, :60] = final_items

            if problem.n_var > 60:
                X[i, 60:] = np.random.randint(1, 3, 15)

        return X


def _repair_gene(ga_coding):
    ga_coding = ga_coding.copy()
    unique_items = set(ga_coding)
    missing_items = set(range(1, 6)) - unique_items

    if not missing_items:
        return ga_coding

    ga_coding_list = ga_coding.tolist()
    for item in missing_items:
        idx = np.random.randint(0, len(ga_coding_list))
        ga_coding_list[idx] = item

    return np.array(ga_coding_list, dtype=int)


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
            n_var = 75
            xl = np.array([1] * 60 + [1] * 15)
            xu = np.array([5] * 60 + [2] * 15)

        super().__init__(n_var=n_var, n_obj=2, n_constr=0, xl=xl, xu=xu, **kwargs)

    def _evaluate(self, x, out, *args, **kwargs):
        ga_coding = _repair_gene(x[:60].astype(int))

        if self.mode == "fixed":
            ga_truck_sequence = np.full(15, self.fixed_model, dtype=int)
        else:
            ga_truck_sequence = x[60:].astype(int)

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
                # fixed模式：F1=车辆数，F2=低装载率惩罚（只惩罚<50%）
                f1 = total_trucks
                low_util_penalty = 0.0
                if min_vol_util < 0.5:
                    low_util_penalty = (0.5 - min_vol_util) * 10.0
                f2 = low_util_penalty
            elif self.mode == "min_trucks":
                # min_trucks模式：F1=车辆数，F2=利用率惩罚（所有利用率）
                f1 = total_trucks
                f2 = (1 - avg_vol_util) * 10.0 * 10.0
            else:
                # min_cost模式：F1=成本，F2=利用率惩罚（所有利用率）
                f1 = total_cost
                f2 = (1 - avg_vol_util) * 10.0 * 10.0

        out["F"] = np.array([f1, f2], dtype=float)

    def get_detailed_result(self, x):
        items = x[:60].astype(int)
        trucks = np.full(15, self.fixed_model) if self.mode == "fixed" else x[60:].astype(int)
        return Extrempoint_core(items, trucks, min_area=20, return_details=True)
