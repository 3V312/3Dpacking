import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
import copy
import gc
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
from Pack_ExtremPoint import config as pkg_config
from GA.tools.Fitness import PackingProblem, ValidItemSampling
from GA.tools.Analysis import analysis
from GA.tools.Draw import draw_report
from GA.tools.resources import (
    create_ga_algorithm,
    run_ga_with_pool,
    calc_truck_statistics,
    extract_history_f_values
)

def run_ga_task(mode="min_cost", fixed_model=None, n_jobs=4, n_gen=100):
    original_config = copy.deepcopy(pkg_config.ITEMS_CONFIG)
    
    try:
        problem = PackingProblem(mode=mode, fixed_model=fixed_model)
        
        n_trucks = 24 if fixed_model is None else 15
        algorithm = create_ga_algorithm(
            pop_size=100,
            sampling=ValidItemSampling(),
            n_items=50,
            n_trucks=n_trucks,
            item_range=(1, 6),
            truck_range=(1, 17) if fixed_model is None else (1, 3)
        )
        
        res = run_ga_with_pool(problem, algorithm, n_gen=n_gen, n_jobs=n_jobs,
                              seed=1, save_history=True, verbose=True)
        
        if res.X is None:
            return None
        
        history_f = extract_history_f_values(res.history)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        output_dir = r"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result"
        
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(history_f) + 1), history_f, 'b-', linewidth=2, label='最优适应度')
        plt.axhline(y=res.F[0], color='r', linestyle='--', alpha=0.7, label=f'最终最优: {res.F[0]:.0f}')
        plt.scatter([len(history_f)], [res.F[0]], color='red', s=100, zorder=5)
        plt.text(len(history_f), res.F[0] + 50, f'{res.F[0]:.0f}', ha='left', fontsize=10)
        plt.scatter([1], [history_f[0]], color='green', s=100, zorder=5)
        plt.text(1, history_f[0] + 50, f'{history_f[0]:.0f}', ha='right', fontsize=10)
        
        plt.title(f"GA 优化收敛曲线 ({mode}) - {n_gen}代", fontsize=14, fontweight='bold')
        plt.xlabel("进化代数", fontsize=12)
        plt.ylabel("最优目标值（运输成本）", fontsize=12)
        plt.legend(loc='upper right', fontsize=11)
        plt.grid(True, ls='--', alpha=0.6)
        plt.xlim(1, len(history_f))
        
        y_margin = (max(history_f) - min(history_f)) * 0.1
        plt.ylim(min(history_f) - y_margin, max(history_f) + y_margin)
        plt.tight_layout()
        
        conv_plot_path = f"{output_dir}\\Convergence_{mode}_{timestamp}.png"
        plt.savefig(conv_plot_path, dpi=150, bbox_inches='tight')
        plt.show()
        
        best_x = res.X
        detailed_result = problem.get_detailed_result(best_x)
        if not detailed_result:
            return None
        
        detailed_result["ga_coding"] = best_x.astype(int)
        stats = calc_truck_statistics(detailed_result.get("history", []))
        
        total_items = sum(pkg_config.ITEMS_CONFIG[g]['count'] for g in pkg_config.ITEMS_CONFIG)
        total_cost = detailed_result.get("total_cost", 0)
        cost_per_item = total_cost / total_items if total_items > 0 else 0
        
        structured_data = analysis(detailed_result)
        plot_save_path = f"{output_dir}\\Plots_{timestamp}"
        draw_report(
            structured_data=structured_data,
            history=res.history,
            pareto_front=None,
            output_dir=plot_save_path
        )
        
        single_data = {
            '优化模式': [mode],
            '最优目标值': [float(res.F[0])],
            '实际车辆数': [detailed_result.get("total_trucks", 0)],
            '总运输成本': [total_cost],
            '单件平均成本': [cost_per_item],
            '平均体积利用率': [stats['avg_vol_util']],
            '最高体积利用率': [stats['max_vol_util']],
            '最低体积利用率': [stats['min_vol_util']],
            '平均重量利用率': [stats['avg_weight_util']],
            '进化代数': [len(history_f)]
        }
        
        df = pd.DataFrame(single_data)
        save_path = f"{output_dir}\\Single_{mode}_{timestamp}.csv"
        df.to_csv(save_path, index=False, encoding='utf-8-sig')

        return structured_data
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return None
    
    finally:
        pkg_config.ITEMS_CONFIG = original_config
        gc.collect()

if __name__ == "__main__":
    run_ga_task(mode="min_cost", fixed_model=1, n_jobs=8, n_gen=3)
