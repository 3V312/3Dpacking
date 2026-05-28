import numpy as np
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.sampling.rnd import Sampling
from Pack_ExtremPoint.Extrempoint_core import Extrempoint_core
class ValidItemSampling(Sampling):
    def _do(self, problem, n_samples, **kwargs):
        X = np.zeros((n_samples, problem.n_var), dtype=int)
        valid_ids = problem.valid_truck_ids if hasattr(problem, 'valid_truck_ids') else list(range(1, 17))
        for i in range(n_samples):
            X[i, :50] = np.random.randint(1, 6, size=50)
            X[i, 50:] = np.random.choice(valid_ids, size=24)
        return X
def repair_gene(ga_coding, valid_truck_ids=None):
    ga_coding = ga_coding.copy().astype(int)
    items_part = ga_coding[:50]
    unique_items = set(items_part)
    missing_items = set(range(1, 6)) - unique_items
    if missing_items:
        items_list = items_part.tolist()
        for item in missing_items:
            idx = np.random.randint(0, len(items_list))
            items_list[idx] = item
        ga_coding[:50] = items_list
    truck_part = ga_coding[50:]
    if valid_truck_ids:
        valid_set = set(valid_truck_ids)
        for i in range(len(truck_part)):
            if truck_part[i] not in valid_set:
                truck_part[i] = np.random.choice(valid_truck_ids)
    else:
        truck_part = np.clip(truck_part, 1, 16)
    ga_coding[50:] = truck_part
    return ga_coding
class PackingProblem(ElementwiseProblem):
    def __init__(self, mode="min_cost", fixed_model=None, valid_truck_config=None, valid_items_config=None, **kwargs):
        self.mode = mode
        self.fixed_model = fixed_model
        self.current_truck_config = valid_truck_config if valid_truck_config else {}
        self.current_items_config = valid_items_config if valid_items_config else {}
        self.valid_truck_ids = list(self.current_truck_config.keys()) if valid_truck_config else list(range(1, 17))
        n_var = 74
        xl = np.array([1] * 50 + [min(self.valid_truck_ids)] * 24)
        xu = np.array([5] * 50 + [max(self.valid_truck_ids)] * 24)
        n_obj = 2 if mode == "multi_obj" else 1
        super().__init__(n_var=n_var, n_obj=n_obj, n_constr=0, xl=xl, xu=xu, **kwargs)
    def _evaluate(self, x, out, *args, **kwargs):
        if self.mode == "multi_obj":
            return self._evaluate_multi(x, out)
        repaired_x = repair_gene(x, self.valid_truck_ids)
        ga_coding = repaired_x[:50]
        if self.mode == "fixed":
            ga_truck_sequence = np.full(15, self.fixed_model, dtype=int)
        else:
            truck_codes = repaired_x[50:]
            ga_truck_sequence = np.tile(truck_codes, (15 // len(truck_codes)) + 1)[:15]
        result = Extrempoint_core(
            ga_coding, 
            ga_truck_sequence, 
            min_area=20, 
            return_details=False,
            truck_config=self.current_truck_config,
            items_config=self.current_items_config
        )
        if not result:
            f1 = 50000.0
        else:
            f1 = float(result.get("total_cost", 50000))
        out["F"] = np.array([f1], dtype=float)
    def get_detailed_result(self, x):
        repaired_x = repair_gene(x, self.valid_truck_ids)
        items = repaired_x[:50]
        if self.mode == "fixed":
            trucks = np.full(15, self.fixed_model)
        else:
            truck_codes = repaired_x[50:]
            trucks = np.tile(truck_codes, (15 // len(truck_codes)) + 1)[:15]
        return Extrempoint_core(
            items, 
            trucks, 
            min_area=20, 
            return_details=True,
            truck_config=self.current_truck_config,
            items_config=self.current_items_config
        )
    def _evaluate_multi(self, x, out):
        repaired_x = repair_gene(x)
        ga_coding = repaired_x[:50]
        ga_truck_sequence = np.full(15, self.fixed_model, dtype=int)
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
        first_5_trucks = history[:5]
        used_trucks = [rec for rec in first_5_trucks if rec[2] > 0]
        if not used_trucks:
            out["F"] = np.array([0.0, 0.0])
            return
        avg_vol_util = np.mean([rec[2] for rec in used_trucks])
        avg_weight_util = np.mean([rec[3] for rec in used_trucks])
        out["F"] = np.array([-avg_vol_util, -avg_weight_util])
    def get_best_truck_result(self, x):
        repaired_x = repair_gene(x)
        ga_coding = repaired_x[:50]
        ga_truck_sequence = np.full(15, self.fixed_model, dtype=int)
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
        best_idx = None
        best_score = -1
        for i, rec in enumerate(history[:5]):
            score = rec[2] + rec[3]
            if score > best_score:
                best_score = score
                best_idx = i
        if best_idx is None:
            return None
        best_truck_id = history[best_idx][0]
        packed_items = result.get("packed_items", [])
        best_truck_items = [item for item in packed_items if item["truck_id"] == best_truck_id]
        single_truck_result = {
            "total_trucks": 1,
            "total_cost": result.get("total_cost", 0),
            "min_vol_util": history[best_idx][2],
            "avg_vol_util": history[best_idx][2],
            "history": [history[best_idx]],  
            "packed_items": best_truck_items
        }
        return single_truck_result
