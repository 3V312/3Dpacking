import numpy as np
import pandas as pd
from datetime import datetime
import copy
import gc
from Pack_ExtremPoint import config as pkg_config
from GA.tools.Fitness import PackingProblem
from GA.tools.Analysis import analysis
from GA.tools.Draw import draw_report, draw_pareto_front_scatter
from GA.tools.resources import calc_truck_statistics
from pathos.multiprocessing import ProcessingPool as Pool
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair


def run_multi_obj_ga(fixed_model=1, n_jobs=4, n_gen=100, pop_size=100):
    original_config = copy.deepcopy(pkg_config.ITEMS_CONFIG)
    
    try:
        with Pool(n_jobs) as pool:
            problem = PackingProblem(mode="multi_obj", fixed_model=fixed_model)
            problem.elementwise_runner = lambda f, args: pool.map(f, args)
            
            algorithm = NSGA2(
                pop_size=pop_size,
                sampling=IntegerRandomSampling(),
                crossover=SBX(prob=0.9, eta=15, repair=RoundingRepair()),
                mutation=PM(prob=0.1, eta=20, repair=RoundingRepair()),
                eliminate_duplicates=True
            )
            
            res = minimize(problem, algorithm, ('n_gen', n_gen), 
                          seed=1, save_history=True, verbose=True)
        
        if res.X is None:
            return None
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        truck_type = "小车" if fixed_model == 1 else "大车"
        pareto_front = -res.F
        output_dir = r"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result"
        
        vol_range = pareto_front[:, 0] * 100
        weight_range = pareto_front[:, 1] * 100
        
        draw_pareto_front_scatter(vol_range, weight_range, truck_type, timestamp, output_dir)
        
        results_data = []
        for i, (f_vals, x_vals) in enumerate(zip(res.F, res.X)):
            vol_util = -f_vals[0]
            weight_util = -f_vals[1]
            results_data.append({
                '解编号': i + 1,
                '车型': truck_type,
                '体积利用率(%)': round(vol_util * 100, 2),
                '重量利用率(%)': round(weight_util * 100, 2),
                '综合得分(%)': round((vol_util + weight_util) * 100, 2),
                '货物编码': str(x_vals[:50].astype(int).tolist()),
                '车辆编码': str(x_vals[50:].astype(int).tolist())
            })
        
        df_results = pd.DataFrame(results_data)
        csv_path = f"{output_dir}\\Pareto_Solutions_{truck_type}_{timestamp}.csv"
        df_results.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"✓ Pareto解集CSV已保存: {csv_path}")
        
        best_compact_idx = np.argmax(-res.F.sum(axis=1))
        best_x = res.X[best_compact_idx]
        best_truck_result = problem.get_best_truck_result(best_x)
        
        if best_truck_result:
            best_truck_result["ga_coding"] = best_x.astype(int)
            stats = calc_truck_statistics(best_truck_result.get("history", []))
            
            if stats['truck_details']:
                rec = stats['truck_details'][0]
                print(f"\n>>> 最优解详情:")
                print(f"   车辆 ID={rec['truck_id']}, 型号={rec['type']}")
                print(f"   体积利用率={rec['vol_util'] * 100:.2f}%")
                print(f"   重量利用率={rec['weight_util'] * 100:.2f}%")
            
            structured_data = analysis(best_truck_result)
            plot_save_path = f"{output_dir}\\MultiObj_Plots_{truck_type}_{timestamp}"
            draw_report(
                structured_data=structured_data,
                history=res.history,
                pareto_front=pareto_front,
                output_dir=plot_save_path
            )
            print(f"✓ 详细分析报告已保存至: {plot_save_path}")
        
        return res
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return None
    
    finally:
        pkg_config.ITEMS_CONFIG = original_config
        gc.collect()

if __name__ == "__main__":
    run_multi_obj_ga(fixed_model=2, n_jobs=8, n_gen=100, pop_size=100)