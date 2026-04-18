
import os
import pandas as pd
from datetime import datetime


def analysis(result):
    if not result or "packed_items" not in result:
        return {}

    history = result.get("history", [])
    packed_items = result.get("packed_items", [])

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

    _auto_save(structured_data)
    return structured_data


def _auto_save(structured_data, save_dir=r"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result"):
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
        pd.DataFrame(sum_list).to_excel(writer, sheet_name="Summary", index=False)
        pd.DataFrame(det_list).to_excel(writer, sheet_name="Details", index=False)
    print(f">>> Report saved: {path}")
