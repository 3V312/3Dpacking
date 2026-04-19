import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# 【关键】设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize

# 【修复】显式导入算子类
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.inversion import InversionMutation

# 【关键】引入 pathos 进程池
from pathos.multiprocessing import ProcessingPool as Pool

from Draw import draw_report
from Fitness import PackingProblem, ValidItemSampling
from Analysis import analysis


def run_ga_task(mode="min_cost", fixed_model=None, n_jobs=4, n_gen=100):
    # --- 1. 初始化并行环境 ---
    pool = Pool(n_jobs)
    my_runner = lambda f, args: pool.map(f, args)

    # --- 2. 初始化问题 ---
    problem = PackingProblem(
        mode=mode,
        fixed_model=fixed_model,
        elementwise_runner=my_runner
    )

    # --- 3. 配置算法 (实例化算子对象) ---

    algorithm = NSGA2(
        pop_size=50,
        sampling=ValidItemSampling(),
        crossover=TwoPointCrossover(prob=0.9),
        mutation=InversionMutation(prob=0.3),
        eliminate_duplicates=True
    )

    # --- 4. 执行优化 ---
    print(f">>> 并行计算启动 (pathos) | 核心数: {n_jobs} | 模式: {mode}")

    termination = ('n_gen', n_gen)

    res = minimize(
        problem,
        algorithm,
        termination,
        seed=1,
        save_history=True,
        verbose=True
    )

    # 【重要】评估完成后关闭进程池
    pool.close()
    pool.join()

    if res.X is None:
        print("未找到可行解")
        return None

    # --- 5. 可视化与结果处理 ---
    history_f = [h.opt.get("F")[:, 0].min() for h in res.history]
    plt.figure(figsize=(8, 4))
    plt.plot(range(len(history_f)), history_f, 'b-')
    plt.title(f"GA 优化收敛曲线 ({mode})")
    plt.xlabel("代数 ")
    plt.ylabel("最优目标值 ")
    plt.grid(True, ls='--')
    plt.show()

    best_idx = np.argmin(res.F[:, 0])
    best_x = res.X[best_idx]
    detailed_result = problem.get_detailed_result(best_x)
    real_truck_count = detailed_result.get("total_trucks", 0)
    history = detailed_result.get("history", [])
    avg_vol_util = np.mean([r[2] for r in history]) if history else 0

    if res.F.shape[1] >= 2:
        plt.figure(figsize=(7, 5))
        plt.scatter(res.F[:, 0], res.F[:, 1], edgecolors="r", facecolors="none")
        plt.title("Pareto 最优解集")
        if mode == "min_cost":
            plt.xlabel(f"目标 1: 成本")
        else:
            plt.xlabel(f"目标 1: 车辆数")
        if mode == "fixed":
            plt.ylabel(f"目标 2: 低装载率惩罚")
        else:
            plt.ylabel(f"目标 2: 利用率惩罚")
        f1_range = res.F[:, 0].max() - res.F[:, 0].min()
        if f1_range > 0:
            plt.xlim(res.F[:, 0].min() - f1_range * 0.1, res.F[:, 0].max() + f1_range * 0.1)
        f2_range = res.F[:, 1].max() - res.F[:, 1].min()
        if f2_range > 0:
            plt.ylim(res.F[:, 1].min() - f2_range * 0.1, res.F[:, 1].max() + f2_range * 0.1)
        plt.grid(True, ls='--')
        plt.show()

    structured_data = analysis(detailed_result)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    plot_save_path = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\Plots_{timestamp}"
    
    draw_report(
        structured_data=structured_data,
        history=res.history,       
        pareto_front=res.F,        
        output_dir=plot_save_path  
    )

    # 保存帕累托前沿数据
    if res.F is not None:
        import pandas as pd
        pareto_data = {
            'Solution_Index': list(range(len(res.F))),
            'F1_Objective': res.F[:, 0],
            'F2_Objective': res.F[:, 1]
        }
        df = pd.DataFrame(pareto_data)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        save_path = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\Pareto_{mode}_{timestamp}.csv"
        df.to_csv(save_path, index=False)
        print(f">>> 帕累托前沿数据已保存至: {save_path}")

    print(f"\n>>> 任务全部完成！图表已保存至: {plot_save_path}")
    return structured_data


if __name__ == "__main__":
    run_ga_task(mode="fixed", fixed_model=2, n_jobs=8, n_gen=100)