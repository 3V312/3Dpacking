import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
sys.path.append(r'/')
from Pack_ExtremPoint.Extrempoint_core import Extrempoint_core
from Pack_ExtremPoint import config as pkg_config
from GA.tools.Draw import draw_time_serie, draw_time_complexity, draw_loglog_complexity
import copy
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def run_time_sensitivity():
    baseline_config = {
        "G1": 800,
        "G2": 1000,
        "G3": 300,
        "G4": 400,
        "G5": 500
    }
    fixed_ga_coding = [4, 5, 1, 2, 3]
    fixed_truck_sequence = [2, 2, 1, 1, 2, 1, 2]
    ratios = np.arange(0.5, 2.05, 0.1)
    results = []
    original_config = copy.deepcopy(pkg_config.ITEMS_CONFIG)
    
    try:
        for idx, ratio in enumerate(ratios):
            new_counts = {cat: int(cnt * ratio) for cat, cnt in baseline_config.items()}
            new_total = sum(new_counts.values())
            
            for cat, cnt in new_counts.items():
                pkg_config.ITEMS_CONFIG[cat]["count"] = cnt
            
            times = []
            for _ in range(3):
                t0 = time.perf_counter()
                Extrempoint_core(fixed_ga_coding, fixed_truck_sequence, min_area=25, return_details=False)
                times.append(time.perf_counter() - t0)
            
            results.append({
                'Ratio': ratio,
                'Total_Items': new_total,
                'Avg_Time': np.mean(times),
                'Min_Time': np.min(times),
                'Max_Time': np.max(times),
                'Std_Time': np.std(times)
            })
            print(f"[{idx+1}/{len(ratios)}] {ratio:.1f}x | {new_total}件 | 平均:{np.mean(times):.4f}s", flush=True)
    
    finally:
        pkg_config.ITEMS_CONFIG = original_config
    
    if not results:
        print("\n未获得有效数据！")
        return
    
    df = results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    output_dir = r"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result"
    
    ratios_arr = np.array([r['Ratio'] for r in df])
    total_items_arr = np.array([r['Total_Items'] for r in df])
    avg_times_arr = np.array([r['Avg_Time'] for r in df])
    std_times_arr = np.array([r['Std_Time'] for r in df])
    
    time_range = avg_times_arr.max() - avg_times_arr.min()
    use_ms = time_range < 0.1
    time_unit = '毫秒 (ms)' if use_ms else '秒 (s)'
    time_factor = 1000 if use_ms else 1
    
    avg_times_plot = avg_times_arr * time_factor
    std_times_plot = std_times_arr * time_factor
    
    draw_time_serie(
        x=ratios_arr,
        y_mean=avg_times_plot,
        y_std=std_times_plot,
        xlabel='问题规模倍数（相对于基准 3000 件）',
        ylabel=f'装箱算法运行时间（{time_unit}）',
        title='图1：装箱时间随问题规模的变化（0.5倍 ~ 2.0倍）',
        save_path=f"{output_dir}\\Time_Sensitivity_{timestamp}.png",
        color='#2E86AB',
        marker='o',
        show_labels=True,
        time_unit=time_unit.split()[0][0]
    )
    
    draw_time_complexity(
        x=total_items_arr,
        y_mean=avg_times_plot,
        y_std=std_times_plot,
        xlabel='货物总数量（件）',
        ylabel=f'装箱算法运行时间（{time_unit}）',
        title='图2：装箱时间与实际货物数量的关系',
        save_path=f"{output_dir}\\Time_vs_Items_{timestamp}.png",
        color='#A23B72',
        marker='s'
    )
    
    draw_loglog_complexity(
        x=total_items_arr,
        y=avg_times_arr,
        xlabel='货物总数量（件，对数坐标）',
        ylabel='装箱算法运行时间（秒，对数坐标）',
        title='图3：时间复杂度分析（对数坐标）',
        save_path=f"{output_dir}\\Time_Complexity_{timestamp}.png",
        color='#F18F01',
        marker='^'
    )
    
    plt.show()
    
    excel_path = f"{output_dir}\\Time_Sensitivity_Data_{timestamp}.xlsx"
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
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
                '平均时间(秒)': f"{r['Avg_Time']:.6f}",
                '最小时间(秒)': f"{r['Min_Time']:.6f}",
                '最大时间(秒)': f"{r['Max_Time']:.6f}",
                '标准差(秒)': f"{r['Std_Time']:.6f}",
                '平均时间(毫秒)': f"{r['Avg_Time']*1000:.3f}"
            })
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_excel(writer, sheet_name='时间与规模关系', index=False)
        
        config_info = pd.DataFrame([
            ['实验目的', '测试装箱算法运行时间随问题规模的变化'],
            ['基准货物配置', 'G1=800, G2=1000, G3=300, G4=400, G5=500 (总计3000)'],
            ['测试范围', '0.5x ~ 2.0x (步长0.1x，共16个测试点)'],
            ['固定货物编码', str(fixed_ga_coding)],
            ['固定车辆编码', str(fixed_truck_sequence)],
            ['最小底面积(min_area)', '25'],
            ['每次运行次数', '3次取平均值'],
            ['计时方法', 'time.perf_counter() (高精度)'],
            ['详细输出', 'return_details=False (仅测量核心算法时间)'],
            ['实验时间', datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
        ], columns=['配置项', '值'])
        config_info.to_excel(writer, sheet_name='实验配置', index=False)
        
        raw_data = pd.DataFrame(df)
        raw_data.columns = ['规模倍数', '货物总数', '平均时间(秒)', '最小时间(秒)', '最大时间(秒)', '标准差(秒)']
        raw_data.to_excel(writer, sheet_name='原始数据', index=False)
    
    print(f"\n✓ Excel 报告: {excel_path}")
    print("=" * 70)
    print("时间灵敏度分析 - 完成")
    print("=" * 70)

if __name__ == "__main__":
    run_time_sensitivity()
