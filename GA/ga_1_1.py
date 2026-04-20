import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import copy
import gc

# 【关键】设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pathos.multiprocessing import ProcessingPool as Pool

from Fitness import PackingProblem, ValidItemSampling

from pymoo.operators.repair.rounding import RoundingRepair
from pathos.multiprocessing import ProcessingPool as Pool

from Fitness import PackingProblem, ValidItemSampling
from Analysis import analysis
from Draw import draw_report


def run_multi_obj_ga(fixed_model=1, n_jobs=4, n_gen=100, pop_size=100):
    """
    双目标优化主函数

    参数:
        fixed_model: 固定车型 (1=小车, 2=大车)
        n_jobs: 并行核心数
        n_gen: 进化代数
        pop_size: 种群大小
    """
    from Pack_ExtremPoint import config as pkg_config
    original_config = copy.deepcopy(pkg_config.ITEMS_CONFIG)

    try:
        # --- 1. 初始化并行环境 ---
        with Pool(n_jobs) as pool:
            my_runner = lambda f, args: pool.map(f, args)

            # --- 2. 初始化问题 ---
            problem = PackingProblem(mode="multi_obj", fixed_model=fixed_model)
            problem.elementwise_runner = my_runner

            # --- 3. 配置 NSGA-II 算法 ---
            algorithm = NSGA2(
                pop_size=pop_size,
                sampling=IntegerRandomSampling(),
                crossover=SBX(prob=0.9, eta=15, repair=RoundingRepair()),
                mutation=PM(prob=0.1, eta=20, repair=RoundingRepair()),
                eliminate_duplicates=True
            )

            # --- 4. 执行优化 ---
            truck_type = "小车" if fixed_model == 1 else "大车"
            print(f">>> 双目标优化启动 (NSGA-II) | 车型: {truck_type} | 核心数: {n_jobs}")
            print(f">>> 目标1: 最大化体积利用率 | 目标2: 最大化重量利用率")
            print(f">>> 约束: 最多5辆车,取最优一辆\n")

            termination = ('n_gen', n_gen)

            res = minimize(
                problem,
                algorithm,
                termination,
                seed=1,
                save_history=True,
                verbose=True
            )

        # --- 5. 结果处理 ---
        if res.X is None:
            print("!!! 未找到可行解")
            return None

        print(f"\n>>> 优化完成! 找到 {len(res.F)} 个 Pareto 最优解")

        # --- 6. 绘制 Pareto 前沿 ---
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")

        # 提取 Pareto 前沿(取负值还原为正值)
        pareto_front = -res.F  # 转换为正的利用率

        plt.figure(figsize=(10, 7))
        scatter = plt.scatter(pareto_front[:, 0] * 100, pareto_front[:, 1] * 100,
                              c='red', s=100, edgecolors='darkred', linewidths=2,
                              alpha=0.7, zorder=5)

        # 【关键修复】根据数据范围动态调整坐标轴，避免点重叠
        vol_range = pareto_front[:, 0] * 100
        weight_range = pareto_front[:, 1] * 100
        
        vol_min, vol_max = vol_range.min(), vol_range.max()
        weight_min, weight_max = weight_range.min(), weight_range.max()
        
        # 添加小边距（5%），确保点不会被边界遮挡
        vol_margin = (vol_max - vol_min) * 0.05 if vol_max > vol_min else 0.5
        weight_margin = (weight_max - weight_min) * 0.05 if weight_max > weight_min else 0.5
        
        plt.xlim(vol_min - vol_margin, vol_max + vol_margin)
        plt.ylim(weight_min - weight_margin, weight_max + weight_margin)
        
        # 【关键】设置高精度刻度（小数点后2位）
        import matplotlib.ticker as ticker
        ax = plt.gca()
        ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
        
        # 添加网格线以便观察点之间的差异
        plt.grid(True, linestyle='--', alpha=0.6, which='both')
        ax.minorticks_on()
        ax.grid(which='minor', linestyle=':', alpha=0.3)

        # 添加标题和标签
        plt.xlabel('体积利用率 (%)', fontsize=13, fontweight='bold')
        plt.ylabel('重量利用率 (%)', fontsize=13, fontweight='bold')
        plt.title(f'Pareto 最优前沿 (车型: {truck_type})\nNSGA-II 双目标优化',
                  fontsize=14, fontweight='bold')

        # 添加统计信息
        best_vol_idx = np.argmax(pareto_front[:, 0])
        best_weight_idx = np.argmax(pareto_front[:, 1])

        plt.annotate(f'最高体积: {pareto_front[best_vol_idx, 0] * 100:.2f}%',
                     xy=(pareto_front[best_vol_idx, 0] * 100, pareto_front[best_vol_idx, 1] * 100),
                     xytext=(10, 10), textcoords='offset points',
                     bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                     arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'),
                     fontsize=9)

        plt.annotate(f'最高重量: {pareto_front[best_weight_idx, 1] * 100:.2f}%',
                     xy=(pareto_front[best_weight_idx, 0] * 100, pareto_front[best_weight_idx, 1] * 100),
                     xytext=(10, -20), textcoords='offset points',
                     bbox=dict(boxstyle='round,pad=0.5', fc='lightblue', alpha=0.7),
                     arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'),
                     fontsize=9)
        
        # 【新增】为每个点添加编号标注，方便区分
        for i, (vol, weight) in enumerate(zip(vol_range, weight_range)):
            plt.annotate(f'{i+1}', 
                        xy=(vol, weight),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=7, color='darkred',
                        bbox=dict(boxstyle='circle,pad=0.3', fc='white', alpha=0.7))

        plt.tight_layout()
        pareto_path = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\Pareto_Front_{truck_type}_{timestamp}.png"
        plt.savefig(pareto_path, dpi=150, bbox_inches='tight')
        print(f">>> Pareto 前沿图已保存: {pareto_path}")
        plt.show()

        # --- 7. 输出详细结果 ---
        print(f"\n{'=' * 70}")
        print(f">>> Pareto 最优解详情 (共 {len(res.F)} 个)")
        print(f"{'=' * 70}")

        for i, (f_vals, x_vals) in enumerate(zip(res.F, res.X)):
            vol_util = -f_vals[0] * 100
            weight_util = -f_vals[1] * 100

            # 解码基因
            ga_coding = x_vals[:50].astype(int)
            truck_genes = x_vals[50:].astype(int)

            print(f"\n解 {i + 1}:")
            print(f"  体积利用率: {vol_util:.2f}%")
            print(f"  重量利用率: {weight_util:.2f}%")
            print(f"  综合得分:   {vol_util + weight_util:.2f}")
            print(f"  货物编码(前20位): {ga_coding[:20]}")
            print(f"  车辆编码: {truck_genes}")

        print(f"\n{'=' * 70}")

        # --- 8. 保存结果数据 ---
        import pandas as pd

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
        csv_path = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\Pareto_Solutions_{truck_type}_{timestamp}.csv"
        df_results.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f">>> 结果数据已保存: {csv_path}")

        # --- 9. 可视化最优解的详细信息 ---
        best_compact_idx = np.argmax(-res.F.sum(axis=1))
        best_x = res.X[best_compact_idx]

        # 【关键修复】只获取综合得分最高的那辆车的详细信息
        best_truck_result = problem.get_best_truck_result(best_x)
        if best_truck_result:
            # 【关键】将基因编码注入到结果字典中
            best_truck_result["ga_coding"] = best_x.astype(int)

            history = best_truck_result.get("history", [])
            if history:
                print(f"\n>>> 最优解详细装箱方案 (综合得分最高的单车):")
                print(f"{'=' * 70}")
                rec = history[0]
                print(f"车辆 ID={rec[0]}, 型号={rec[1]}, "
                      f"体积利用率={rec[2] * 100:.2f}%, "
                      f"重量利用率={rec[3] * 100:.2f}%")

                # 【新增】调用分析函数保存 Excel 报告（只包含最优车辆）
                structured_data = analysis(best_truck_result)

                # 【新增】调用绘图函数保存详细图表（只画最优车辆的3D图）
                plot_save_path = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\MultiObj_Plots_{truck_type}_{timestamp}"
                draw_report(
                    structured_data=structured_data,
                    history=res.history,
                    pareto_front=pareto_front,
                    output_dir=plot_save_path
                )
                print(f">>> 详细分析报告已保存至: {plot_save_path}")

        print(f"\n>>> 双目标优化全部完成!")
        return res

    except Exception as e:
        print(f"!!! 运行出错: {str(e)}")
        import traceback
        traceback.print_exc()
        return None
    finally:
        pkg_config.ITEMS_CONFIG = original_config
        gc.collect()
if __name__ == "__main__":
    run_multi_obj_ga(fixed_model=2, n_jobs=8, n_gen=100, pop_size=100)