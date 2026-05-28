import sys
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
import copy
import gc
sys.path.append(r'/')
from Pack_ExtremPoint import config as pkg_config
from GA.tools.Draw import draw_sensitivity_line, draw_sensitivity_dual_axis
from GA.tools.resources import (
    create_ga_algorithm, 
    run_ga_with_pool, 
    calc_truck_statistics,
    save_sensitivity_excel
)
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def run_ga_min_cost(n_jobs=4, n_gen=50, pop_size=100):
    from GA.tools.Fitness import PackingProblem, ValidItemSampling
    
    original_config = copy.deepcopy(pkg_config.ITEMS_CONFIG)
    original_truck_config = copy.deepcopy(pkg_config.TRUCK_CONFIG)
    
    try:
        problem = PackingProblem(
            mode="min_cost", 
            fixed_model=None,
            valid_truck_config=pkg_config.TRUCK_CONFIG,
            valid_items_config=pkg_config.ITEMS_CONFIG
        )
        
        algorithm = create_ga_algorithm(
            pop_size=pop_size,
            sampling=ValidItemSampling(),
            n_items=50,
            n_trucks=10,
            item_range=(1, 6),
            truck_range=(1, 3)
        )
        
        res = run_ga_with_pool(problem, algorithm, n_gen=n_gen, n_jobs=n_jobs, 
                              seed=1, save_history=False, verbose=False)
        
        if res.X is None:
            return None, None
        
        detailed_result = problem.get_detailed_result(res.X)
        if not detailed_result:
            return None, None
        
        return float(res.F[0]), detailed_result
    
    finally:
        pkg_config.ITEMS_CONFIG = original_config
        pkg_config.TRUCK_CONFIG = original_truck_config
        gc.collect()

def run_cost_sensitivity():
    baseline_config = {
        "G1": 800,
        "G2": 1000,
        "G3": 300,
        "G4": 400,
        "G5": 500
    }
    ratios = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9, 2.1, 2.3]
    results = []
    original_config = copy.deepcopy(pkg_config.ITEMS_CONFIG)
    
    try:
        for idx, ratio in enumerate(ratios):
            new_counts = {cat: int(cnt * ratio) for cat, cnt in baseline_config.items()}
            new_total = sum(new_counts.values())
            
            for cat, cnt in new_counts.items():
                pkg_config.ITEMS_CONFIG[cat]["count"] = cnt
            
            best_cost, detailed_result = run_ga_min_cost(n_jobs=8, n_gen=30, pop_size=100)
            
            if best_cost is None or detailed_result is None:
                print(f"[{idx+1}/{len(ratios)}] {ratio}x - 失败", flush=True)
                continue
            
            stats = calc_truck_statistics(detailed_result.get("history", []))
            
            results.append({
                'Ratio': ratio,
                'Total_Items': new_total,
                'Best_Cost': best_cost,
                'Total_Trucks': detailed_result.get("total_trucks", 0),
                'Total_Cost': detailed_result.get("total_cost", 0),
                'Avg_Vol_Util': stats['avg_vol_util'],
                'Avg_Weight_Util': stats['avg_weight_util']
            })
            
            print(f"[{idx+1}/{len(ratios)}] {ratio}x | {new_total}件 | "
                  f"成本:{best_cost:.0f} | 车辆:{detailed_result.get('total_trucks', 0)}", flush=True)
    
    finally:
        pkg_config.ITEMS_CONFIG = original_config
    
    if not results:
        print("\n未获得有效数据！")
        return
    
    df = pd.DataFrame(results)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    output_dir = r"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result"
    
    ratios_arr = df['Ratio'].values
    total_items_arr = df['Total_Items'].values
    best_costs_arr = df['Best_Cost'].values
    total_trucks_arr = df['Total_Trucks'].values
    avg_vol_util_arr = df['Avg_Vol_Util'].values * 100
    avg_weight_util_arr = df['Avg_Weight_Util'].values * 100
    
    draw_sensitivity_line(
        x=ratios_arr, y=best_costs_arr,
        xlabel='问题规模倍数（相对于基准 3000 件）',
        ylabel='最优运输成本（元）',
        title='图1：运输成本随货物规模的变化（0.5倍 ~ 2.3倍）',
        save_path=f"{output_dir}\\Cost_Sensitivity_{timestamp}.png",
        color='#264653', marker='o', markersize=8
    )
    
    plt.figure(figsize=(10, 6))
    plt.plot(total_items_arr, best_costs_arr, 's-', color='#2A9D8F',
             markersize=7, label='实测最优成本', zorder=3)
    if len(total_items_arr) > 2:
        coeffs = np.polyfit(total_items_arr, best_costs_arr, 1)
        trend_line = np.polyval(coeffs, total_items_arr)
        plt.plot(total_items_arr, trend_line, '--', color='gray', linewidth=1.5,
                 label='线性拟合趋势', alpha=0.7)
    plt.xlabel('货物总数量（件）', fontsize=12, fontweight='bold')
    plt.ylabel('最优运输成本（元）', fontsize=12, fontweight='bold')
    plt.title('图2：运输成本与实际货物数量的关系', fontsize=14, fontweight='bold')
    plt.legend(loc='upper left', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.6, zorder=0)
    plt.tight_layout()
    save_path2 = f"{output_dir}\\Cost_vs_Items_{timestamp}.png"
    plt.savefig(save_path2, dpi=150, bbox_inches='tight')
    print(f"✓ 图表已保存: {save_path2}")
    
    draw_sensitivity_dual_axis(
        x=ratios_arr,
        y1=total_trucks_arr,
        y2=np.column_stack([avg_vol_util_arr, avg_weight_util_arr]),
        label1='实际车辆数',
        label2='平均体积利用率',
        xlabel='问题规模倍数（相对于基准 3000 件）',
        ylabel_left='实际车辆数（辆）',
        ylabel_right='利用率（%）',
        title='图3：车辆数与利用率随货物规模的变化',
        save_path=f"{output_dir}\\Trucks_Utilization_{timestamp}.png",
        color1='#E76F51',
        color2='#2A9D8F'
    )
    
    plt.show()
    
    config_info = [
        ['实验目的', '测试 GA 最优解（min_cost）随货物规模的变化'],
        ['基准货物配置', 'G1=800, G2=1000, G3=300, G4=400, G5=500 (总计3000)'],
        ['测试范围', '0.5x ~ 2.3x (均匀分布10个测试点)'],
        ['GA 并行核心数', '8'],
        ['GA 进化代数', '30'],
        ['GA 种群大小', '100'],
        ['每次运行次数', '1次（无重复）'],
        ['优化模式', 'min_cost（最小化运输成本）'],
        ['车型选择', '多车型自动选择（fixed_model=None）'],
        ['实验时间', datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
    ]
    
    csv_path, excel_path = save_sensitivity_excel(
        df=df,
        export_cols=['Ratio', 'Total_Items', 'Best_Cost', 'Total_Trucks', 
                    'Total_Cost', 'Avg_Vol_Util', 'Avg_Weight_Util'],
        timestamp=timestamp,
        output_dir=output_dir,
        sheet_name='成本与规模关系',
        config_info=config_info
    )


if __name__ == "__main__":
    run_cost_sensitivity()
