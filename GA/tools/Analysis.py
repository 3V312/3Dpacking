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
    ga_coding = result.get("ga_coding", None)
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
    total_weight_util = 0
    total_vol_util = 0
    for rec in history:
        total_weight_util += rec[3]  
        total_vol_util += rec[2]  
    avg_weight_util = total_weight_util / len(history) if history else 0
    avg_vol_util = total_vol_util / len(history) if history else 0
    overview = {
        "总运输车辆数": total_trucks,
        "总运输成本": total_cost,
        "平均载重率": avg_weight_util,
        "平均载容率": avg_vol_util
    }
    if ga_coding is not None:
        overview["GA_Coding_Items"] = str(ga_coding[:50].tolist())
        overview["GA_Coding_Trucks"] = str(ga_coding[50:].tolist())
    auto_save(structured_data, overview)
    return structured_data
def auto_save(structured_data, overview=None, save_dir=r"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result"):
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
        if overview:
            overview_df = pd.DataFrame([overview])
            overview_df.to_excel(writer, sheet_name="Overview", index=False)
        pd.DataFrame(sum_list).to_excel(writer, sheet_name="Summary", index=False)
        pd.DataFrame(det_list).to_excel(writer, sheet_name="Details", index=False)
