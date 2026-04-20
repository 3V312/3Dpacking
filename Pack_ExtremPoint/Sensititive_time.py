"""
时间灵敏度分析：测试装箱算法运行时间随问题规模的变化关系

实验设计：
- 固定编码：货物序列 [4,5,1,2,3]，车辆序列 [2,2,1,1,2,1,2]
- 变化因素：货物总数规模（0.5x ~ 2.0x，步长 0.1x）
- 测量指标：单次装箱算法执行时间（秒）
- 基准配置：G1=800, G2=1000, G3=300, G4=400, G5=500 (总计 3000)
"""
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime

sys.path.append(r'D:\PyCharm 2025.2.3\PROJECTS\3Dpacking')
from Pack_ExtremPoint.Extrempoint_core import Extrempoint_core
from Pack_ExtremPoint import config as pkg_config
import copy

# 【关键】设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def run_time_sensitivity():
    """执行时间灵敏度分析"""
    
    # 基准配置（原始数量）
    baseline_config = {
        "G1": 800,
        "G2": 1000,
        "G3": 300,
        "G4": 400,
        "G5": 500
    }
    baseline_total = sum(baseline_config.values())  # 3000
    
    # 固定的 GA 编码
    fixed_ga_coding = [4, 5, 1, 2, 3]
    fixed_truck_sequence = [2, 2, 1, 1, 2, 1, 2]
    
    # 灵敏度分析参数
    ratios = np.arange(0.5, 2.05, 0.1)  # 0.5, 0.6, ..., 2.0 (共16个点)
    results = []
    
    print("=" * 70)
    print("时间灵敏度分析 - 开始")
    print("=" * 70)
    print(f"基准货物总数: {baseline_total}")
    print(f"测试范围: {ratios[0]}x ~ {ratios[-1]}x")
    print(f"测试点数: {len(ratios)}")
    print(f"固定编码 - 货物: {fixed_ga_coding}, 车辆: {fixed_truck_sequence}")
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
            
            # 【精确计时】多次运行取平均值以提高精度
            num_runs = 3  # 每个规模运行3次取平均
            run_times = []
            
            print(f"\n[{idx+1}/{len(ratios)}] 规模: {ratio:.1f}x | 货物总数: {new_total}", flush=True)
            
            for run_idx in range(num_runs):
                start_time = time.perf_counter()  # 使用高精度计时器
                
                # 调用核心装箱函数（不返回详细信息以提升速度）
                result = Extrempoint_core(
                    fixed_ga_coding, 
                    fixed_truck_sequence, 
                    min_area=25, 
                    return_details=False
                )
                
                end_time = time.perf_counter()
                elapsed = end_time - start_time
                run_times.append(elapsed)
                
                if result is None:
                    print(f"  ⚠ 第{run_idx+1}次运行失败！", flush=True)
            
            # 计算统计量
            avg_time = np.mean(run_times)
            min_time = np.min(run_times)
            max_time = np.max(run_times)
            
            results.append({
                'Ratio': ratio,
                'Total_Items': new_total,
                'Avg_Time': avg_time,
                'Min_Time': min_time,
                'Max_Time': max_time,
                'Std_Time': np.std(run_times)
            })
            
            print(f"  ✓ 平均时间: {avg_time:.4f}s | 范围: [{min_time:.4f}s, {max_time:.4f}s]", flush=True)
    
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
    avg_times_arr = np.array([r['Avg_Time'] for r in df])
    std_times_arr = np.array([r['Std_Time'] for r in df])
    
    # 【关键优化】判断是否需要转换为毫秒单位
    time_range = avg_times_arr.max() - avg_times_arr.min()
    use_ms = time_range < 0.1  # 如果时间差异小于0.1秒，使用毫秒
    
    if use_ms:
        avg_times_plot = avg_times_arr * 1000  # 转换为毫秒
        std_times_plot = std_times_arr * 1000
        time_unit = '毫秒 (ms)'
        time_factor = 1000
    else:
        avg_times_plot = avg_times_arr
        std_times_plot = std_times_arr
        time_unit = '秒 (s)'
        time_factor = 1
    
    # --- 图1：时间 vs 问题规模（倍数）---
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    
    # 绘制主曲线
    ax1.plot(ratios_arr, avg_times_plot, 'o-', color='#2ca02c', linewidth=2.5, 
             markersize=8, label='平均时间', zorder=3)
    
    # 添加误差带（标准差）
    ax1.fill_between(ratios_arr, 
                     avg_times_plot - std_times_plot, 
                     avg_times_plot + std_times_plot, 
                     alpha=0.2, color='#2ca02c', label='正负一倍标准差')
    
    # 【自适应纵轴】根据数据范围动态调整
    y_min = max(0, avg_times_plot.min() - std_times_plot.max())
    y_max = avg_times_plot.max() + std_times_plot.max()
    y_margin = (y_max - y_min) * 0.15  # 15% 的边距
    ax1.set_ylim(y_min - y_margin, y_max + y_margin)
    
    # 添加数值标签（每隔一个点显示，避免拥挤）
    for i, (x, y) in enumerate(zip(ratios_arr, avg_times_plot)):
        if i % 2 == 0:  # 每隔一个点标注
            ax1.text(x, y + y_margin * 0.3, f'{y:.2f}{time_unit.split()[0][0]}', 
                    ha='center', va='bottom', fontsize=8)
    
    ax1.set_xlabel('问题规模倍数（相对于基准 3000 件）', fontsize=12, fontweight='bold')
    ax1.set_ylabel(f'装箱算法运行时间（{time_unit}）', fontsize=12, fontweight='bold')
    ax1.set_title('图1：装箱时间随问题规模的变化（0.5倍 ~ 2.0倍）', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=11)
    ax1.grid(True, linestyle='--', alpha=0.6, zorder=0)
    ax1.set_xticks(ratios_arr)
    ax1.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    save_path1 = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\Time_Sensitivity_{timestamp}.png"
    plt.savefig(save_path1, dpi=150, bbox_inches='tight')
    print(f"\n✓ 图表已保存: {save_path1}")
    
    # --- 图2：时间 vs 实际货物数量（更直观的横轴）---
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    
    ax2.plot(total_items_arr, avg_times_plot, 's-', color='#d62728', linewidth=2.5, 
             markersize=7, label='平均时间', zorder=3)
    ax2.fill_between(total_items_arr, 
                     avg_times_plot - std_times_plot, 
                     avg_times_plot + std_times_plot, 
                     alpha=0.2, color='#d62728')
    
    # 【自适应纵轴】
    y_min = max(0, avg_times_plot.min() - std_times_plot.max())
    y_max = avg_times_plot.max() + std_times_plot.max()
    y_margin = (y_max - y_min) * 0.15
    ax2.set_ylim(y_min - y_margin, y_max + y_margin)
    
    # 添加趋势线（二次拟合）
    if len(total_items_arr) > 2:
        coeffs = np.polyfit(total_items_arr, avg_times_plot, 2)
        trend_line = np.polyval(coeffs, total_items_arr)
        ax2.plot(total_items_arr, trend_line, '--', color='gray', linewidth=1.5, 
                 label='二次拟合趋势', alpha=0.7)
    
    ax2.set_xlabel('货物总数量（件）', fontsize=12, fontweight='bold')
    ax2.set_ylabel(f'装箱算法运行时间（{time_unit}）', fontsize=12, fontweight='bold')
    ax2.set_title('图2：装箱时间与实际货物数量的关系', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper left', fontsize=11)
    ax2.grid(True, linestyle='--', alpha=0.6, zorder=0)
    
    plt.tight_layout()
    save_path2 = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\Time_vs_Items_{timestamp}.png"
    plt.savefig(save_path2, dpi=150, bbox_inches='tight')
    print(f"✓ 图表已保存: {save_path2}")
    
    # --- 图3：对数坐标图（观察增长趋势）---
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    
    ax3.loglog(total_items_arr, avg_times_arr, '^-', color='#9467bd', linewidth=2.5, 
               markersize=8, label='实测数据', zorder=3)
    
    # 添加参考线（线性增长 O(n) 和平方增长 O(n²)）
    ref_n = avg_times_arr[0] * (total_items_arr / total_items_arr[0])
    ref_n2 = avg_times_arr[0] * (total_items_arr / total_items_arr[0]) ** 2
    ax3.loglog(total_items_arr, ref_n, ':', color='green', linewidth=1.5, label='线性增长', alpha=0.7)
    ax3.loglog(total_items_arr, ref_n2, ':', color='red', linewidth=1.5, label='平方增长', alpha=0.7)
    
    ax3.set_xlabel('货物总数量（件，对数坐标）', fontsize=12, fontweight='bold')
    ax3.set_ylabel('装箱算法运行时间（秒，对数坐标）', fontsize=12, fontweight='bold')
    ax3.set_title('图3：时间复杂度分析（对数坐标）', fontsize=14, fontweight='bold')
    ax3.legend(loc='upper left', fontsize=11)
    ax3.grid(True, linestyle='--', alpha=0.6, which='both', zorder=0)
    
    plt.tight_layout()
    save_path3 = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\Time_Complexity_{timestamp}.png"
    plt.savefig(save_path3, dpi=150, bbox_inches='tight')
    print(f"✓ 图表已保存: {save_path3}")
    
    plt.show()
    
    # ==================== 导出 Excel 记录 ====================
    excel_path = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\Time_Sensitivity_Data_{timestamp}.xlsx"
    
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
                '平均时间(秒)': f"{r['Avg_Time']:.6f}",
                '最小时间(秒)': f"{r['Min_Time']:.6f}",
                '最大时间(秒)': f"{r['Max_Time']:.6f}",
                '标准差(秒)': f"{r['Std_Time']:.6f}",
                '平均时间(毫秒)': f"{r['Avg_Time']*1000:.3f}"
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_excel(writer, sheet_name='时间与规模关系', index=False)
        
        # Sheet 2: 实验配置信息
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
        
        # Sheet 3: 原始数据（便于后续分析）
        raw_data = pd.DataFrame(df)
        raw_data.columns = ['规模倍数', '货物总数', '平均时间(秒)', '最小时间(秒)', '最大时间(秒)', '标准差(秒)']
        raw_data.to_excel(writer, sheet_name='原始数据', index=False)
    
    print(f"✓ Excel 数据已保存: {excel_path}")
    
    # ==================== 输出统计摘要 ====================
    print("\n" + "=" * 70)
    print("时间灵敏度分析 - 完成")
    print("=" * 70)
    print(f"\n{'规模倍数':<10} {'货物总数':<12} {'平均时间(s)':<14} {'标准差(s)':<12}")
    print("-" * 70)
    for r in df:
        print(f"{r['Ratio']:<10.1f} {r['Total_Items']:<12} {r['Avg_Time']:<14.6f} {r['Std_Time']:<12.6f}")
    
    # 计算增长率
    if len(df) > 1:
        first = df[0]
        last = df[-1]
        scale_ratio = last['Total_Items'] / first['Total_Items']
        time_ratio = last['Avg_Time'] / first['Avg_Time'] if first['Avg_Time'] > 0 else 0
        
        print(f"\n📊 增长分析:")
        print(f"   规模增长: {first['Total_Items']} → {last['Total_Items']} ({scale_ratio:.2f}倍)")
        print(f"   时间增长: {first['Avg_Time']:.6f}s → {last['Avg_Time']:.6f}s ({time_ratio:.2f}倍)")
        
        if time_ratio > 0 and scale_ratio > 1:
            complexity_estimate = np.log(time_ratio) / np.log(scale_ratio)
            print(f"   估算复杂度: O(n^{complexity_estimate:.2f})")
    
    print(f"\n✓ 所有结果已保存至 result 文件夹")
    print("=" * 70)


if __name__ == "__main__":
    run_time_sensitivity()
