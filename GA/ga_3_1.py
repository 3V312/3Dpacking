"""
成本灵敏度分析：测试 GA 最优解（min_cost）随货物规模的变化关系

实验设计：
- 优化模式：min_cost（最小化运输成本）
- 变化因素：货物总数规模（0.5x ~ 2.3x，均匀分布10个点）
- 测量指标：GA 求得的最优运输成本、车辆数、利用率等
- 基准配置：G1=800, G2=1000, G3=300, G4=400, G5=500 (总计 3000)
- GA 参数：n_jobs=4, n_gen=50, pop_size=100
- 运行策略：每个规模运行 1 次
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
import copy
import gc

sys.path.append(r'D:\PyCharm 2025.2.3\PROJECTS\3Dpacking')
from Pack_ExtremPoint import config as pkg_config

# 【关键】设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def run_ga_min_cost(n_jobs=4, n_gen=50, pop_size=100):
    """
    运行单目标 GA 优化（min_cost 模式）
    返回最优成本和详细结果
    """
    from pymoo.algorithms.soo.nonconvex.ga import GA
    from pymoo.optimize import minimize
    from pymoo.operators.selection.tournament import TournamentSelection
    from pymoo.algorithms.soo.nonconvex.ga import comp_by_cv_and_fitness
    from pymoo.operators.crossover.pntx import TwoPointCrossover
    from pymoo.core.mutation import Mutation
    from pathos.multiprocessing import ProcessingPool as Pool

    from GA.Fitness import PackingProblem, ValidItemSampling

    class HybridMutation(Mutation):
        """全离散混合变异"""
        def __init__(self, prob_item=0.2, prob_truck=0.3):
            super().__init__()
            self.prob_item = prob_item
            self.prob_truck = prob_truck

        def _do(self, problem, X, **kwargs):
            X = X.copy()
            n_rows, n_cols = X.shape
            mask_item = np.random.random((n_rows, 50)) < self.prob_item
            random_items = np.random.randint(1, 6, size=(n_rows, 50))
            X[:, :50][mask_item] = random_items[mask_item]
            mask_truck = np.random.random((n_rows, 10)) < self.prob_truck
            random_trucks = np.random.randint(1, 3, size=(n_rows, 10))
            X[:, 50:][mask_truck] = random_trucks[mask_truck]
            return X

    original_config = copy.deepcopy(pkg_config.ITEMS_CONFIG)

    try:
        with Pool(n_jobs) as pool:
            my_runner = lambda f, args: pool.map(f, args)

            problem = PackingProblem(mode="min_cost", fixed_model=None)
            problem.elementwise_runner = my_runner

            algorithm = GA(
                pop_size=pop_size,
                sampling=ValidItemSampling(),
                selection=TournamentSelection(func_comp=comp_by_cv_and_fitness, pressure=2),
                crossover=TwoPointCrossover(prob=0.85),
                mutation=HybridMutation(prob_item=0.2, prob_truck=0.3),
                eliminate_duplicates=False
            )

            termination = ('n_gen', n_gen)

            res = minimize(
                problem,
                algorithm,
                termination,
                seed=1,
                save_history=False,
                verbose=False
            )

        if res.X is None:
            return None, None

        # 获取详细结果
        best_x = res.X
        detailed_result = problem.get_detailed_result(best_x)

        if not detailed_result:
            return None, None

        best_cost = float(res.F[0])

        return best_cost, detailed_result

    finally:
        pkg_config.ITEMS_CONFIG = original_config
        gc.collect()


def run_cost_sensitivity():
    """执行成本灵敏度分析"""

    # 基准配置（原始数量）
    baseline_config = {
        "G1": 800,
        "G2": 1000,
        "G3": 300,
        "G4": 400,
        "G5": 500
    }
    baseline_total = sum(baseline_config.values())  # 3000

    # 灵敏度分析参数（均匀分布 10 个点）
    ratios = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9, 2.1, 2.3]
    results = []

    print("=" * 70)
    print("成本灵敏度分析 - 开始")
    print("=" * 70)
    print(f"基准货物总数: {baseline_total}")
    print(f"测试范围: {ratios[0]}x ~ {ratios[-1]}x")
    print(f"测试点数: {len(ratios)}")
    print(f"GA 参数: n_jobs=4, n_gen=50, pop_size=100")
    print("=" * 70)

    original_config = copy.deepcopy(pkg_config.ITEMS_CONFIG)

    try:
        for idx, ratio in enumerate(ratios):
            # 计算新规模下的各类货物数量（保持比例不变）
            new_counts = {}
            for cat, base_count in baseline_config.items():
                new_counts[cat] = int(base_count * ratio)

            new_total = sum(new_counts.values())

            # 临时修改全局配置
            for cat, count in new_counts.items():
                pkg_config.ITEMS_CONFIG[cat]["count"] = count

            print(f"\n[{idx+1}/{len(ratios)}] 规模: {ratio:.1f}x | 货物总数: {new_total}", flush=True)

            # 运行 GA 优化
            best_cost, detailed_result = run_ga_min_cost(n_jobs=8, n_gen=30, pop_size=100)

            if best_cost is None or detailed_result is None:
                print(f"  ⚠ GA 优化失败！", flush=True)
                continue

            # 提取关键指标
            total_trucks = detailed_result.get("total_trucks", 0)
            total_cost = detailed_result.get("total_cost", 0)

            # 计算平均利用率
            history = detailed_result.get("history", [])
            if history:
                used_trucks = [rec for rec in history if rec[2] > 0]
                avg_vol_util = np.mean([rec[2] for rec in used_trucks]) if used_trucks else 0
                avg_weight_util = np.mean([rec[3] for rec in used_trucks]) if used_trucks else 0
            else:
                avg_vol_util = 0
                avg_weight_util = 0

            results.append({
                'Ratio': ratio,
                'Total_Items': new_total,
                'Best_Cost': best_cost,
                'Total_Trucks': total_trucks,
                'Total_Cost': total_cost,
                'Avg_Vol_Util': avg_vol_util,
                'Avg_Weight_Util': avg_weight_util
            })

            print(f"  ✓ 最优成本: {best_cost:.2f} 元 | 车辆数: {total_trucks} | "
                  f"体积利用率: {avg_vol_util*100:.2f}% | 重量利用率: {avg_weight_util*100:.2f}%",
                  flush=True)

    finally:
        # 恢复原始配置
        pkg_config.ITEMS_CONFIG = original_config

    # ==================== 数据处理与可视化 ====================
    if not results:
        print("\n❌ 未获得有效数据！")
        return

    df = results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")

    # 转换为 numpy 数组便于绘图
    ratios_arr = np.array([r['Ratio'] for r in df])
    total_items_arr = np.array([r['Total_Items'] for r in df])
    best_costs_arr = np.array([r['Best_Cost'] for r in df])
    total_trucks_arr = np.array([r['Total_Trucks'] for r in df])
    avg_vol_util_arr = np.array([r['Avg_Vol_Util'] for r in df]) * 100  # 转换为百分比
    avg_weight_util_arr = np.array([r['Avg_Weight_Util'] for r in df]) * 100

    # --- 图1：最优成本 vs 货物规模倍数（主图）---
    fig1, ax1 = plt.subplots(figsize=(10, 6))

    ax1.plot(ratios_arr, best_costs_arr, 'o-', color='#2ca02c', linewidth=2.5,
             markersize=8, label='最优运输成本', zorder=3)

    # 【自适应纵轴】
    y_min = best_costs_arr.min()
    y_max = best_costs_arr.max()
    y_margin = (y_max - y_min) * 0.15 if y_max > y_min else y_max * 0.15
    ax1.set_ylim(y_min - y_margin, y_max + y_margin)

    # 添加数值标签（每隔一个点显示，避免拥挤）
    for i, (x, y) in enumerate(zip(ratios_arr, best_costs_arr)):
        if i % 2 == 0:
            ax1.text(x, y + y_margin * 0.3, f'{y:.0f}',
                    ha='center', va='bottom', fontsize=8)

    ax1.set_xlabel('问题规模倍数（相对于基准 3000 件）', fontsize=12, fontweight='bold')
    ax1.set_ylabel('最优运输成本（元）', fontsize=12, fontweight='bold')
    ax1.set_title('图1：运输成本随货物规模的变化（0.5倍 ~ 2.3倍）', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=11)
    ax1.grid(True, linestyle='--', alpha=0.6, zorder=0)
    ax1.set_xticks(ratios_arr)
    ax1.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    save_path1 = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\Cost_Sensitivity_{timestamp}.png"
    plt.savefig(save_path1, dpi=150, bbox_inches='tight')
    print(f"\n✓ 图表已保存: {save_path1}")

    # --- 图2：最优成本 vs 实际货物数量（带线性拟合）---
    fig2, ax2 = plt.subplots(figsize=(10, 6))

    ax2.plot(total_items_arr, best_costs_arr, 's-', color='#d62728', linewidth=2.5,
             markersize=7, label='实测最优成本', zorder=3)

    # 添加趋势线（线性拟合）
    if len(total_items_arr) > 2:
        coeffs = np.polyfit(total_items_arr, best_costs_arr, 1)
        trend_line = np.polyval(coeffs, total_items_arr)
        ax2.plot(total_items_arr, trend_line, '--', color='gray', linewidth=1.5,
                 label='线性拟合趋势', alpha=0.7)

    # 【自适应纵轴】
    y_min = best_costs_arr.min()
    y_max = best_costs_arr.max()
    y_margin = (y_max - y_min) * 0.15 if y_max > y_min else y_max * 0.15
    ax2.set_ylim(y_min - y_margin, y_max + y_margin)

    ax2.set_xlabel('货物总数量（件）', fontsize=12, fontweight='bold')
    ax2.set_ylabel('最优运输成本（元）', fontsize=12, fontweight='bold')
    ax2.set_title('图2：运输成本与实际货物数量的关系', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper left', fontsize=11)
    ax2.grid(True, linestyle='--', alpha=0.6, zorder=0)

    plt.tight_layout()
    save_path2 = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\Cost_vs_Items_{timestamp}.png"
    plt.savefig(save_path2, dpi=150, bbox_inches='tight')
    print(f"✓ 图表已保存: {save_path2}")

    # --- 图3：车辆数/利用率 vs 货物规模（双轴图）---
    fig3, ax3 = plt.subplots(figsize=(10, 6))

    # 左纵轴：车辆数
    line1 = ax3.plot(ratios_arr, total_trucks_arr, '^-', color='#9467bd', linewidth=2.5,
                     markersize=8, label='实际车辆数', zorder=3)
    ax3.set_xlabel('问题规模倍数（相对于基准 3000 件）', fontsize=12, fontweight='bold')
    ax3.set_ylabel('实际车辆数（辆）', fontsize=12, fontweight='bold', color='#9467bd')
    ax3.tick_params(axis='y', labelcolor='#9467bd')

    # 右纵轴：利用率
    ax4 = ax3.twinx()
    line2 = ax4.plot(ratios_arr, avg_vol_util_arr, 'D-', color='#ff7f0e', linewidth=2.5,
                     markersize=7, label='平均体积利用率', zorder=3)
    line3 = ax4.plot(ratios_arr, avg_weight_util_arr, 's-', color='#1f77b4', linewidth=2.5,
                     markersize=7, label='平均重量利用率', zorder=3)
    ax4.set_ylabel('利用率（%）', fontsize=12, fontweight='bold')
    ax4.tick_params(axis='y')

    # 合并图例
    lines = line1 + line2 + line3
    labels = [l.get_label() for l in lines]
    ax3.legend(lines, labels, loc='upper left', fontsize=10)

    ax3.set_title('图3：车辆数与利用率随货物规模的变化', fontsize=14, fontweight='bold')
    ax3.grid(True, linestyle='--', alpha=0.6, zorder=0)
    ax3.set_xticks(ratios_arr)
    ax3.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    save_path3 = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\Trucks_Utilization_{timestamp}.png"
    plt.savefig(save_path3, dpi=150, bbox_inches='tight')
    print(f"✓ 图表已保存: {save_path3}")

    plt.show()

    # ==================== 导出 Excel 记录 ====================
    excel_path = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\Cost_Sensitivity_Data_{timestamp}.xlsx"

    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        # Sheet 1: 汇总数据
        summary_data = []
        for r in df:
            summary_data.append({
                '规模倍数': f"{r['Ratio']:.1f}x",
                '货物总数': r['Total_Items'],
                'G1数量': int(800 * r['Ratio']),
                'G2数量': int(1000 * r['Ratio']),
                'G3数量': int(300 * r['Ratio']),
                'G4数量': int(400 * r['Ratio']),
                'G5数量': int(500 * r['Ratio']),
                '最优成本(元)': f"{r['Best_Cost']:.2f}",
                '车辆总数': r['Total_Trucks'],
                '平均体积利用率(%)': f"{r['Avg_Vol_Util']*100:.2f}",
                '平均重量利用率(%)': f"{r['Avg_Weight_Util']*100:.2f}"
            })

        summary_df = pd.DataFrame(summary_data)
        summary_df.to_excel(writer, sheet_name='成本与规模关系', index=False)

        # Sheet 2: 实验配置信息
        config_info = pd.DataFrame([
            ['实验目的', '测试 GA 最优解（min_cost）随货物规模的变化'],
            ['基准货物配置', 'G1=800, G2=1000, G3=300, G4=400, G5=500 (总计3000)'],
            ['测试范围', '0.5x ~ 2.3x (均匀分布10个测试点)'],
            ['GA 并行核心数', '4'],
            ['GA 进化代数', '50'],
            ['GA 种群大小', '100'],
            ['每次运行次数', '1次（无重复）'],
            ['优化模式', 'min_cost（最小化运输成本）'],
            ['车型选择', '多车型自动选择（fixed_model=None）'],
            ['实验时间', datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
        ], columns=['配置项', '值'])

        config_info.to_excel(writer, sheet_name='实验配置', index=False)

        # Sheet 3: 原始数据（便于后续分析）
        raw_data = pd.DataFrame(df)
        raw_data.columns = ['规模倍数', '货物总数', '最优成本', '车辆总数',
                           '总运输成本', '平均体积利用率', '平均重量利用率']
        raw_data.to_excel(writer, sheet_name='原始数据', index=False)

    print(f"✓ Excel 数据已保存: {excel_path}")

    # ==================== 输出统计摘要 ====================
    print("\n" + "=" * 70)
    print("成本灵敏度分析 - 完成")
    print("=" * 70)
    print(f"\n{'规模倍数':<10} {'货物总数':<12} {'最优成本(元)':<14} {'车辆数':<10} {'体积利用率':<12} {'重量利用率':<12}")
    print("-" * 70)
    for r in df:
        print(f"{r['Ratio']:<10.1f} {r['Total_Items']:<12} {r['Best_Cost']:<14.2f} "
              f"{r['Total_Trucks']:<10} {r['Avg_Vol_Util']*100:<12.2f}% {r['Avg_Weight_Util']*100:<12.2f}%")

    # 计算增长率
    if len(df) > 1:
        first = df[0]
        last = df[-1]
        scale_ratio = last['Total_Items'] / first['Total_Items']
        cost_ratio = last['Best_Cost'] / first['Best_Cost'] if first['Best_Cost'] > 0 else 0

        print(f"\n📊 增长分析:")
        print(f"   规模增长: {first['Total_Items']} → {last['Total_Items']} ({scale_ratio:.2f}倍)")
        print(f"   成本增长: {first['Best_Cost']:.2f} → {last['Best_Cost']:.2f} ({cost_ratio:.2f}倍)")

        # 计算单位成本
        first_unit_cost = first['Best_Cost'] / first['Total_Items'] if first['Total_Items'] > 0 else 0
        last_unit_cost = last['Best_Cost'] / last['Total_Items'] if last['Total_Items'] > 0 else 0
        print(f"   单位成本: {first_unit_cost:.2f} 元/件 → {last_unit_cost:.2f} 元/件")

        if cost_ratio > 0 and scale_ratio > 1:
            complexity_estimate = np.log(cost_ratio) / np.log(scale_ratio)
            print(f"   估算成本增长指数: O(n^{complexity_estimate:.2f})")

    print(f"\n✓ 所有结果已保存至 result 文件夹")
    print("=" * 70)


if __name__ == "__main__":
    run_cost_sensitivity()


