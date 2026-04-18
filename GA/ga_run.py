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

from Draw import draw_complete_report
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

    # 【设置交叉概率】默认为 0.9，即 90% 的子代会发生交叉
    crossover_op = TwoPointCrossover(prob=0.9)

    # 【设置变异概率】默认为 1/n_var，这里手动设为 0.2 以增加多样性
    mutation_op = InversionMutation(prob=0.3)

    algorithm = NSGA2(
        pop_size=20,
        sampling=ValidItemSampling(),
        crossover=crossover_op,
        mutation=mutation_op,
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

    if res.F.shape[1] >= 2:
        plt.figure(figsize=(7, 5))
        plt.scatter(res.F[:, 0], res.F[:, 1], edgecolors="r", facecolors="none")
        plt.title("Pareto 最优解集")
        plt.xlabel("目标 1: 成本/车辆数")
        plt.ylabel("目标 2: -体积利用率")
        plt.show()

    best_idx = np.argmin(res.F[:, 0])
    best_x = res.X[best_idx]
    detailed_result = problem.get_detailed_result(best_x)
    structured_data = analysis(detailed_result)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    plot_save_path = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\Plots_{timestamp}"
    
    draw_complete_report(
        structured_data=structured_data,
        history=res.history,       
        pareto_front=res.F,        
        output_dir=plot_save_path  
    )

    print(f"\n>>> 任务全部完成！图表已保存至: {plot_save_path}")
    return structured_data


if __name__ == "__main__":
    run_ga_task(mode="fixed", fixed_model=1, n_jobs=4, n_gen=50)