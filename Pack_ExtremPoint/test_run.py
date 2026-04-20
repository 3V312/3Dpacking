"""

测试函数，自己编码一种染色体，直接传入极点法。接受极点法传出的详细坐标和车的数据，并调用画图函数draw
"""
import sys
import time
import cProfile
import pstats
from io import StringIO
from datetime import datetime
sys.path.append(r'D:\PyCharm 2025.2.3\PROJECTS\3Dpacking')
from Pack_ExtremPoint.Extrempoint_core import Extrempoint_core
from GA.Analysis import analysis
from GA.Draw import draw_report

def run_test():
    
    start_time = time.time()
    
    mock_ga_coding = [4,5,1,2,3]
    # 【修改】测试16种车型的兼容性：使用多种车型组合
    mock_truck_sequence = [1, 8, 3, 15, 6, 7, 2, 4, 10, 13, 5, 9, 11, 14, 12, 16]

    # 性能分析
    profiler = cProfile.Profile()
    profiler.enable()
    
    result = Extrempoint_core(mock_ga_coding, mock_truck_sequence, 25, return_details=True)
    
    # profiler.disable()
    
    elapsed_time = time.time() - start_time
    print(f"\n>>> 总耗时: {elapsed_time:.2f} 秒")
    
    # 输出性能报告（按累计时间排序，显示前20个）
    s = StringIO()
    ps = pstats.Stats(profiler, stream=s).sort_stats('cumulative')
    ps.print_stats(20)
    print("\n>>> 性能分析报告（前20个最耗时函数）:")
    print(s.getvalue())
    
    # 调用分析函数
    if result:
        print("\n>>> 分析结果:")
        print(f"总运输车辆数: {result['total_trucks']}")
        print(f"总运输成本: {result['total_cost']}")
        print(f"最小载容率: {result['min_vol_util']:.4f}")
        print(f"平均载容率: {result['avg_vol_util']:.4f}")
        
        # 打印每辆车的详细信息
        if 'history' in result:
            print("\n>>> 各车辆详情:")
            for rec in result['history']:
                truck_id, model_id, vol_util, weight_util = rec
                from Pack_ExtremPoint.config import TRUCK_CONFIG
                model_name = TRUCK_CONFIG[model_id]['model_name']
                print(f"  车{truck_id}: {model_name}(ID={model_id}) | 体积利用率:{vol_util*100:.2f}% | 重量利用率:{weight_util*100:.2f}%")
        
        # 调用analysis函数生成详细报告（只传1个参数）
        structured_data = analysis(result)
        print("\n>>> 分析报告已生成")
        
        # 调用画图函数
        if structured_data:
            print("\n>>> 正在绘制装箱图...")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M")
            plot_save_path = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\Test_Plots_{timestamp}"
            draw_report(structured_data, output_dir=plot_save_path)
            print(f"\n>>> 装箱图已生成: {plot_save_path}/")
if __name__ == "__main__":
    run_test()