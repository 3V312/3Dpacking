"""

测试函数，自己编码一种染色体，直接传入极点法。接受极点法传出的详细坐标和车的数据，并调用画图函数draw
"""
import sys
import time
sys.path.append(r'D:\PyCharm 2025.2.3\PROJECTS\3Dpacking')
from Extrempoint_core import Extrempoint_core
from GA.Analysis import analysis

def run_test():
    start_time = time.time()
    
    mock_ga_coding = [4,5,1,2,3]
    mock_truck_sequence = [1]

    result = Extrempoint_core(mock_ga_coding, mock_truck_sequence, 25 * 35, return_details=True)

    elapsed_time = time.time() - start_time
    print(f"\n>>> 总耗时: {elapsed_time:.2f} 秒")




if __name__ == "__main__":
    run_test()