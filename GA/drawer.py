import os
import sys
import pandas as pd
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from GA.Draw import draw_complete_report

def draw_from_excel(excel_path, output_dir=None):
    if not os.path.exists(excel_path):
        print(f"错误：找不到文件 {excel_path}")
        return

    print(f">>> 正在读取报表: {excel_path}")
    
    # 1. 直接读取指定的英文 Sheet
    df_summary = pd.read_excel(excel_path, sheet_name="Summary")
    df_details = pd.read_excel(excel_path, sheet_name="Details")

    # 2. 重构为绘图所需的结构化数据
    structured_data = {}
    
    # 处理汇总信息 (Summary)
    for _, row in df_summary.iterrows():
        t_id = row['TruckID']
        structured_data[t_id] = {
            "info": {
                "Model": row['Model'],
                "VolUtil": row['VolUtil'],
                "WeightUtil": row['WeightUtil']
            },
            "boxes": []
        }

    # 处理明细信息 (Details)
    for _, row in df_details.iterrows():
        t_id = row['TruckID']
        if t_id in structured_data:
            structured_data[t_id]["boxes"].append({
                "ItemID": row['ItemID'],
                "Start_X": row['Start_X'], 
                "Start_Y": row['Start_Y'], 
                "Start_Z": row['Start_Z'],
                "Load_L": row['Load_L'], 
                "Load_W": row['Load_W'], 
                "Load_H": row['Load_H'],
                "Orientation": row['Orientation']
            })

    # 3. 调用绘图模块生成图片
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        output_dir = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\ReDraw_{timestamp}"

    draw_complete_report(structured_data=structured_data, output_dir=output_dir)
    print(">>> 绘图完成！")

if __name__ == "__main__":
    # 【注意】请确保这里的路径指向你实际存在的 Excel 文件
    target_excel = r"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\test_1_20260418_133824.xlsx"
    
    if os.path.exists(target_excel):
        draw_from_excel(target_excel)
    else:
        print("文件不存在，请检查路径。")

