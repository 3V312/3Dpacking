import numpy as np
from Pack_ExtremPoint.config import ITEMS_CONFIG, TRUCK_CONFIG
from Pack_ExtremPoint.pack import pack, update_max_weight
from Pack_ExtremPoint.resources import Item, GlobalClass, Truck

_GLOBAL_ITEMS_CONFIG = ITEMS_CONFIG
_GLOBAL_TRUCK_CONFIG = TRUCK_CONFIG

def Extrempoint_core(ga_coding, ga_truck_sequence, min_area, return_details=False):
    #类型转换
    if isinstance(ga_coding, np.ndarray):
        ga_coding = ga_coding.astype(int).tolist()
    if isinstance(ga_truck_sequence, np.ndarray):
        ga_truck_sequence = ga_truck_sequence.astype(int).tolist()
    #初始化
    inventory = {f"G{i}": [] for i in range(1, 6)}
    all_items_list = []

    for i in range(1, 6):
        g_id = f"G{i}"
        if g_id not in _GLOBAL_ITEMS_CONFIG:
            continue

        cfg = _GLOBAL_ITEMS_CONFIG[g_id]
        cat = cfg["category"]
        constraint = cfg.get("orientation_constraint")

        for j in range(1, cfg["count"] + 1):
            item = Item(
                item_id=f"{g_id}_{j}",
                l=cfg["dims"][0],
                w=cfg["dims"][1],
                h=cfg["dims"][2],
                weight=cfg["weight"],
                category=cat,
                orientation_constraint=constraint
            )
            inventory[g_id].append(item)
            all_items_list.append(item)

    num_trucks = len(ga_truck_sequence)
    if num_trucks == 0:
        return None

    first_model = ga_truck_sequence[0]
    t_cfg = _GLOBAL_TRUCK_CONFIG[first_model]

    global_sys = GlobalClass(truck_specs_list=[], items_list=all_items_list, min_area=min_area)

    global_sys.current_truck = Truck(first_model, t_cfg["L"], t_cfg["W"], t_cfg["H"], t_cfg["max_weight"], t_cfg["cost"])
    global_sys.current_truck.truck_id = 1
    global_sys.total_truck_count = 1
    global_sys.total_cost = t_cfg["cost"]
    global_sys.max_weight = t_cfg["max_weight"]
    global_sys.height_map = np.zeros((t_cfg["L"], t_cfg["W"]), dtype=np.int16)
    global_sys.oriented_map = np.zeros((t_cfg["L"], t_cfg["W"]), dtype=bool)
    global_sys.extreme_points = [(0, 0, 0, 0, 0)]
    global_sys.history_records = []

    truck_seq_idx = 1

    # 循环装箱
    gene_idx = 0
    num_cats = len(ga_coding)
    consecutive_fails = 0

    while True:
        start_z = min(p[2] for p in global_sys.extreme_points) if global_sys.extreme_points else 0

        rem_dict = {k: len(v) for k, v in inventory.items() if len(v) > 0}
        if not rem_dict:
            global_sys.update_record()
            break

        cat_key = f"G{ga_coding[gene_idx]}"

        if not inventory[cat_key]:
            gene_idx = (gene_idx + 1) % num_cats
            continue

        current_item = inventory[cat_key][0]
        result = pack(global_sys, current_item)

        if result == "SUCCESS":
            inventory[cat_key].pop(0)
            consecutive_fails = 0
            # 检查是否层已满
            # 判断标准：放置后最小z坐标增大，说明空缺被填平，层已满
            if global_sys.extreme_points:
                new_min_z = min(p[2] for p in global_sys.extreme_points)
                if new_min_z > start_z:
                    # 最小z坐标增大了，说明填平了一层
                    # print(f"[DEBUG] LAYER_FULL detected! start_z={start_z}, new_min_z={new_min_z}")
                    if start_z == 0:
                        update_max_weight(global_sys)
                    # 直接处理LAYER_FULL逻辑
                    current_min_z = min(p[2] for p in global_sys.extreme_points)
                    distance = global_sys.current_truck.H - current_min_z
                    # print(f"[DEBUG] LAYER_FULL triggered! distance={distance}, H={global_sys.current_truck.H}")
                    if 43 < distance < 100:
                        gene_idx = 3  # 切换到易碎品
                        # print(f"[DEBUG] Switching to fragile items (G3)")
                    else:
                        gene_idx = (gene_idx + 1) % num_cats  # 切换到下一个货物类型
                        # print(f"[DEBUG] Switching to next category, gene_idx={gene_idx}")
                    # 跳过当前inventory中为空的货物类型，找到下一个有货的类型
                    for _ in range(5):
                        cat_key_check = f"G{ga_coding[gene_idx]}"
                        if inventory[cat_key_check]:
                            break
                        gene_idx = (gene_idx + 1) % num_cats
                    # 层满不是失败，重置失败计数
                    consecutive_fails = 0
                    continue
        elif result == "CATEGORY_FAIL":
            gene_idx = (gene_idx + 1) % num_cats
            consecutive_fails += 1
            active_cats_count = len([k for k, v in inventory.items() if len(v) > 0])
            if consecutive_fails >= active_cats_count:
                result = "TRUCK_END"


        if result == "TRUCK_END":
            global_sys.update_record()
            next_model = ga_truck_sequence[truck_seq_idx % num_trucks]

            truck_seq_idx += 1
            global_sys.open_new_truck(next_model)
            consecutive_fails = 0

    # 结果处理
    min_vol_util = 1.0
    avg_vol_util = 1.0
    if global_sys.history_records:
        min_vol_util = min(record[2] for record in global_sys.history_records if len(record) >= 3)
        avg_vol_util = np.mean([record[2] for record in global_sys.history_records if len(record) >= 3])
    
    res = {
        "total_trucks": global_sys.total_truck_count,
        "total_cost": global_sys.total_cost,
        "min_vol_util": min_vol_util,
        "avg_vol_util": avg_vol_util,
    }
    if return_details:
        res["packed_items"] = [
            {"id": i.item_id, "truck_id": i.truck_id, "pos": i.pos, "orient": i.current_orient,"orient_map": i.possible_orientations}
            for i in all_items_list if i.is_packed
        ]
        res["history"] = global_sys.history_records  # 添加历史记录
    return res