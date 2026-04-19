import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# 【关键】设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.optimize import minimize

# 【修复】显式导入算子类
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.pm import PolynomialMutation
from pymoo.operators.mutation.inversion import InversionMutation
from pymoo.core.mutation import Mutation

# 【关键】引入 pathos 进程池
from pathos.multiprocessing import ProcessingPool as Pool

from Draw import draw_report
from Fitness import PackingProblem, ValidItemSampling
from Analysis import analysis


class CombinedMutation(Mutation):
    """组合变异：强多项式变异 + 反转变异"""
    def __init__(self):
        super().__init__()
        self.pm = PolynomialMutation(prob=0.2, eta=8)
        self.inv = InversionMutation(prob=0.5)
    
    def _do(self, problem, X, **kwargs):
        X = self.pm._do(problem, X, **kwargs)
        X = self.inv._do(problem, X, **kwargs)
        return X


class AdaptiveMutation(Mutation):
    """自适应组合变异：前期强探索，后期精细调优"""
    def __init__(self):
        super().__init__()
        self.pm_weak = PolynomialMutation(prob=0.1, eta=30)
        self.pm_strong = PolynomialMutation(prob=0.2, eta=15)
        self.inv = InversionMutation(prob=0.5)
    
    def _do(self, problem, X, **kwargs):
        algorithm = kwargs.get("algorithm", None)
        if algorithm is not None and hasattr(algorithm, 'n_gen'):
            gen = algorithm.n_gen
            # 前 15 代用强变异，之后用弱变异
            if gen < 15:
                X = self.pm_strong._do(problem, X, **kwargs)
            else:
                X = self.pm_weak._do(problem, X, **kwargs)
        else:
            X = self.pm_weak._do(problem, X, **kwargs)
        
        X = self.inv._do(problem, X, **kwargs)
        return X


def run_ga_single_task(mode="min_cost", fixed_model=None, n_jobs=4, n_gen=100):
    # --- 1. 初始化并行环境 ---
    pool = Pool(n_jobs)
    my_runner = lambda f, args: pool.map(f, args)

    # --- 2. 初始化问题 ---
    problem = PackingProblem(
        mode=mode,
        fixed_model=fixed_model
    )
    
    # 设置并行计算
    problem.elementwise_runner = my_runner

    # --- 3. 配置算法 (实例化算子对象) ---

    algorithm = GA(
        pop_size=50,
        sampling=ValidItemSampling(),
        crossover=TwoPointCrossover(prob=0.9),
        mutation=AdaptiveMutation(),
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
    history_f = [h.opt.get("F")[0] for h in res.history]
    plt.figure(figsize=(8, 4))
    plt.plot(range(len(history_f)), history_f, 'b-')
    plt.title(f"GA 优化收敛曲线 ({mode})")
    plt.xlabel("代数 ")
    plt.ylabel("最优目标值 ")
    plt.grid(True, ls='--')
    plt.show()

    best_x = res.X
    detailed_result = problem.get_detailed_result(best_x)
    real_truck_count = detailed_result.get("total_trucks", 0)
    history = detailed_result.get("history", [])
    avg_vol_util = np.mean([r[2] for r in history]) if history else 0

    structured_data = analysis(detailed_result)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    plot_save_path = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\Single_Plots_{timestamp}"
    
    draw_report(
        structured_data=structured_data,
        history=res.history,       
        pareto_front=None,         # 单目标不需要帕累托前沿
        output_dir=plot_save_path  
    )

    # 保存单目标结果数据
    import pandas as pd
    single_data = {
        'Best_Solution_Index': [0],
        'F1_Objective': [res.F[0]],
        'Real_Truck_Count': [real_truck_count],
        'Average_Volume_Utilization': [avg_vol_util]
    }
    df = pd.DataFrame(single_data)
    save_path = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\Single_{mode}_{timestamp}.csv"
    df.to_csv(save_path, index=False)
    print(f">>> 单目标结果数据已保存至: {save_path}")

    print(f"\n>>> 任务全部完成！图表已保存至: {plot_save_path}")
    return structured_data


if __name__ == "__main__":
    run_ga_single_task(mode="fixed", fixed_model=2, n_jobs=8, n_gen=8)