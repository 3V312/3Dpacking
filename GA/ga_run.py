import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import copy
import gc

# 【关键】设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.optimize import minimize
from pymoo.operators.selection.tournament import TournamentSelection
from pymoo.algorithms.soo.nonconvex.ga import comp_by_cv_and_fitness

from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.core.mutation import Mutation

from pathos.multiprocessing import ProcessingPool as Pool

from Draw import draw_report
from Fitness import PackingProblem, ValidItemSampling
from Analysis import analysis


class HybridMutation(Mutation):
    """全离散混合变异：货物和车辆均采用高效的随机替换"""
    def __init__(self, prob_item=0.2, prob_truck=0.3):
        super().__init__()
        self.prob_item = prob_item
        self.prob_truck = prob_truck

    def _do(self, problem, X, **kwargs):
        X = X.copy()
        n_rows, n_cols = X.shape

        # 1. 货物基因（前50位）：在 [1, 5] 范围内随机替换
        mask_item = np.random.random((n_rows, 50)) < self.prob_item
        random_items = np.random.randint(1, 6, size=(n_rows, 50))
        X[:, :50][mask_item] = random_items[mask_item]

        # 2. 车辆基因（后24位）：在 [1, 16] 范围内随机替换
        mask_truck = np.random.random((n_rows, 24)) < self.prob_truck
        random_trucks = np.random.randint(1, 17, size=(n_rows, 24))
        X[:, 50:][mask_truck] = random_trucks[mask_truck]
        
        return X


def run_ga_task(mode="min_cost", fixed_model=None, n_jobs=4, n_gen=100):
    # 【新增】备份原始配置（保持一致性）
    from Pack_ExtremPoint import config as pkg_config
    original_config = copy.deepcopy(pkg_config.ITEMS_CONFIG)
    
    try:
        # --- 1. 初始化并行环境 ---
        with Pool(n_jobs) as pool:
            my_runner = lambda f, args: pool.map(f, args)

            # --- 2. 初始化问题 ---
            problem = PackingProblem(mode=mode, fixed_model=fixed_model)
            problem.elementwise_runner = my_runner

            # --- 3. 配置算法 ---
            algorithm = GA(
                pop_size=100,
                sampling=ValidItemSampling(),
                selection=TournamentSelection(func_comp=comp_by_cv_and_fitness, pressure=2),
                crossover=TwoPointCrossover(prob=0.85),
                mutation=HybridMutation(prob_item=0.2, prob_truck=0.3),
                eliminate_duplicates=False
            )

            # --- 4. 执行优化 ---
            print(f">>> 并行计算启动 (pathos + GA) | 核心数: {n_jobs} | 模式: {mode}")

            termination = ('n_gen', n_gen)

            res = minimize(
                problem,
                algorithm,
                termination,
                seed=1,
                save_history=True,
                verbose=True
            )

        # with 语句块结束时自动执行 pool.close() 和 pool.join()

        if res.X is None:
            print("未找到可行解")
            return None

        # --- 5. 可视化与结果处理 ---
        history_f = [float(h.opt.get("F")[0].item()) if hasattr(h.opt.get("F")[0], 'item') else float(h.opt.get("F")[0]) for h in res.history]
        
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(history_f) + 1), history_f, 'b-', linewidth=2, label='最优适应度')
        
        # 【新增】标注关键信息
        plt.axhline(y=res.F[0], color='r', linestyle='--', alpha=0.7, label=f'最终最优: {res.F[0]:.0f}')
        plt.scatter([len(history_f)], [res.F[0]], color='red', s=100, zorder=5)
        plt.text(len(history_f), res.F[0] + 50, f'{res.F[0]:.0f}', ha='left', fontsize=10)
        
        # 【新增】添加初始值标注
        plt.scatter([1], [history_f[0]], color='green', s=100, zorder=5)
        plt.text(1, history_f[0] + 50, f'{history_f[0]:.0f}', ha='right', fontsize=10)

        plt.title(f"GA 优化收敛曲线 ({mode}) - {n_gen}代", fontsize=14, fontweight='bold')
        plt.xlabel("进化代数", fontsize=12)
        plt.ylabel("最优目标值（运输成本）", fontsize=12)
        plt.legend(loc='upper right', fontsize=11)
        plt.grid(True, ls='--', alpha=0.6)
        plt.xlim(1, len(history_f))
        
        # 【新增】自适应纵轴范围
        y_margin = (max(history_f) - min(history_f)) * 0.1
        plt.ylim(min(history_f) - y_margin, max(history_f) + y_margin)
        
        plt.tight_layout()
        
        # 【修复】统一时间戳
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        conv_plot_path = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\Convergence_{mode}_{timestamp}.png"
        plt.savefig(conv_plot_path, dpi=150, bbox_inches='tight')
        print(f">>> 收敛曲线已保存: {conv_plot_path}")
        
        plt.show()

        best_x = res.X
        detailed_result = problem.get_detailed_result(best_x)
        
        if not detailed_result:
            print("最佳解无法生成详细装箱结果")
            return None

        # 【关键】将基因编码注入到结果字典中，传给 analysis 函数
        detailed_result["ga_coding"] = best_x.astype(int)

        real_truck_count = detailed_result.get("total_trucks", 0)
        total_cost = detailed_result.get("total_cost", 0)
        
        # 【核心修复】从 history 构建 truck_details（替代不存在的字段）
        history = detailed_result.get("history", [])
        truck_details = []
        for rec in history:
            if isinstance(rec, (list, tuple)) and len(rec) >= 4:
                truck_details.append({
                    "truck_id": rec[0],
                    "type": rec[1],
                    "vol_util": rec[2],
                    "weight_util": rec[3]
                })
        
        # 【新增】详细统计信息（使用真实的 truck_details）
        used_trucks = [t for t in truck_details if t.get('vol_util', 0) > 0]
        if used_trucks:
            avg_vol_util = float(np.mean([t['vol_util'] for t in used_trucks]))
            avg_weight_util = float(np.mean([t['weight_util'] for t in used_trucks]))
            max_vol_util = float(np.max([t['vol_util'] for t in used_trucks]))
            min_vol_util = float(np.min([t['vol_util'] for t in used_trucks]))
        else:
            avg_vol_util = avg_weight_util = max_vol_util = min_vol_util = 0
        
        # 【新增】计算货物总数和单件成本
        from Pack_ExtremPoint import config as pkg_config
        total_items = sum(pkg_config.ITEMS_CONFIG[g]['count'] for g in pkg_config.ITEMS_CONFIG)
        cost_per_item = total_cost / total_items if total_items > 0 else 0

        print(f"\n{'='*60}")
        print(f">>> 最终结果汇总")
        print(f"{'='*60}")
        print(f"   总运输车辆数: {real_truck_count}")
        print(f"   总运输成本:   {total_cost:.2f} 元")
        print(f"   单件平均成本: {cost_per_item:.2f} 元/件")
        print(f"   体积利用率:   平均 {avg_vol_util*100:.2f}% | 最高 {max_vol_util*100:.2f}% | 最低 {min_vol_util*100:.2f}%")
        print(f"   重量利用率:   平均 {avg_weight_util*100:.2f}%")
        print(f"   收敛代数:     {len(history_f)} 代")
        print(f"   初始最优值:   {history_f[0]:.0f}")
        print(f"   最终最优值:   {res.F[0]:.0f}")
        if history_f[0] > 0:
            print(f"   改善幅度:     {(1 - res.F[0]/history_f[0])*100:.2f}%")
        print(f"{'='*60}")

        structured_data = analysis(detailed_result)

        plot_save_path = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\Plots_{timestamp}"
        
        draw_report(
            structured_data=structured_data,
            history=res.history,       
            pareto_front=None,         
            output_dir=plot_save_path  
        )

        # 保存结果数据
        import pandas as pd
        single_data = {
            '优化模式': [mode],
            '最优目标值': [float(res.F[0])],
            '实际车辆数': [real_truck_count],
            '总运输成本': [total_cost],
            '单件平均成本': [cost_per_item],
            '平均体积利用率': [avg_vol_util],
            '最高体积利用率': [max_vol_util],
            '最低体积利用率': [min_vol_util],
            '平均重量利用率': [avg_weight_util],
            '进化代数': [len(history_f)]
        }
        df = pd.DataFrame(single_data)
        save_path = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\Single_{mode}_{timestamp}.csv"
        df.to_csv(save_path, index=False, encoding='utf-8-sig')
        print(f">>> 结果数据已保存至: {save_path}")

        print(f"\n>>> 任务全部完成！图表已保存至: {plot_save_path}")
        return structured_data

    except Exception as e:
        print(f"!!! 运行出错: {str(e)}")
        import traceback
        traceback.print_exc()
        return None
    finally:
        # 【关键】恢复配置并清理内存
        pkg_config.ITEMS_CONFIG = original_config
        gc.collect()


if __name__ == "__main__":
    run_ga_task(mode="min_cost", fixed_model=1, n_jobs=8, n_gen=3)
