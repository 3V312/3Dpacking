
import os
import pandas as pd
from datetime import datetime


def analysis(result):
    if not result or "packed_items" not in result:
        return {}

    history = result.get("history", [])
    packed_items = result.get("packed_items", [])
    total_trucks = result.get("total_trucks", 0)
    total_cost = result.get("total_cost", 0)
    
    # 【新增】获取基因编码，如果存在的话
    ga_coding = result.get("ga_coding", None)

    # 结构化数据存储
    structured_data = {
        rec[0]: {"info": {"TruckID": rec[0], "Model": rec[1], "VolUtil": rec[2], "WeightUtil": rec[3]}, "boxes": []}
        for rec in history}

    for item in packed_items:
        t_id = item["truck_id"]
        if t_id not in structured_data:
            continue

        orient_tuple = tuple(item["orient"])
        orient_map = item.get("orient_map", {})
        cn_name = orient_map.get(orient_tuple, "Unknown")

        structured_data[t_id]["boxes"].append({
            "ItemID": item["id"],
            "Start_X": item["pos"][0], "Start_Y": item["pos"][1], "Start_Z": item["pos"][2],
            "Load_L": item["orient"][0], "Load_W": item["orient"][1], "Load_H": item["orient"][2],
            "Orientation": cn_name
        })

    # 计算总载重率和总载容率
    total_weight_util = 0
    total_vol_util = 0
    for rec in history:
        total_weight_util += rec[3]  # WeightUtil
        total_vol_util += rec[2]  # VolUtil
    avg_weight_util = total_weight_util / len(history) if history else 0
    avg_vol_util = total_vol_util / len(history) if history else 0

    # 总览信息
    overview = {
        "总运输车辆数": total_trucks,
        "总运输成本": total_cost,
        "平均载重率": avg_weight_util,
        "平均载容率": avg_vol_util
    }

    # 【新增】将基因编码加入总览信息，方便存入 Excel
    if ga_coding is not None:
        # 将数组转为字符串存储，例如: "[1, 2, 3, ...]"
        overview["GA_Coding_Items"] = str(ga_coding[:50].tolist())
        overview["GA_Coding_Trucks"] = str(ga_coding[50:].tolist())

    _auto_save(structured_data, overview)
    return structured_data


def _auto_save(structured_data, overview=None, save_dir=r"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result"):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    sum_list, det_list = [], []
    for t_id, content in structured_data.items():
        sum_list.append(content["info"])
        for box in content["boxes"]:
            row = {"TruckID": t_id}
            row.update(box)
            det_list.append(row)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(save_dir, f"test_1_{ts}.xlsx")

    with pd.ExcelWriter(path) as writer:
        # 总览工作表
        if overview:
            overview_df = pd.DataFrame([overview])
            overview_df.to_excel(writer, sheet_name="Overview", index=False)
        # 车辆汇总工作表
        pd.DataFrame(sum_list).to_excel(writer, sheet_name="Summary", index=False)
        # 货物明细工作表
        pd.DataFrame(det_list).to_excel(writer, sheet_name="Details", index=False)
    print(f">>> Report saved: {path}")
