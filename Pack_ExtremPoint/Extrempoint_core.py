import numpy as np
from Pack_ExtremPoint.config import ITEMS_CONFIG, TRUCK_CONFIG
from Pack_ExtremPoint.pack import pack
from Pack_ExtremPoint.resources import Item, GlobalClass, Truck

_GLOBAL_ITEMS_CONFIG = ITEMS_CONFIG
_GLOBAL_TRUCK_CONFIG = TRUCK_CONFIG


def Extrempoint_core(ga_coding, ga_truck_sequence, min_area, return_details=False, single_truck_mode=False,
                     max_trucks=None):
    # 类型转换
    if isinstance(ga_coding, np.ndarray):
        ga_coding = ga_coding.astype(int).tolist()
    if isinstance(ga_truck_sequence, np.ndarray):
        ga_truck_sequence = ga_truck_sequence.astype(int).tolist()
    # 初始化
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

    global_sys.current_truck = Truck(first_model, t_cfg["L"], t_cfg["W"], t_cfg["H"], t_cfg["max_weight"],
                                     t_cfg["cost"])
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
    force_fragile = False

    # 【新增】车辆计数器
    trucks_opened = 1

    # 优化：延迟检查计数器（每装N个货物才检查一次填平逻辑）
    items_since_last_check = 0
    CHECK_INTERVAL = 60

    while True:
        rem_dict = {k: len(v) for k, v in inventory.items() if len(v) > 0}
        if not rem_dict:
            global_sys.update_record()
            break

        # 决定当前要装什么
        if force_fragile and inventory.get("G3"):
            cat_key = "G3"
        else:
            cat_key = f"G{ga_coding[gene_idx]}"
            force_fragile = False

        if not inventory[cat_key]:
            gene_idx = (gene_idx + 1) % num_cats
            force_fragile = False
            continue

        current_item = inventory[cat_key][0]
        result = pack(global_sys, current_item)

        if result == "SUCCESS":
            inventory[cat_key].pop(0)
            consecutive_fails = 0
            items_since_last_check += 1

            # 优化：只在达到检查间隔时才执行完整检查
            need_full_check = (items_since_last_check >= CHECK_INTERVAL)

            if need_full_check:
                truck = global_sys.current_truck
                used_volume = truck.load_space
                if used_volume > truck.max_val * 0.7:
                    force_fragile = True
                else:
                    force_fragile = False
                    gene_idx = (gene_idx + 1) % num_cats
                    for _ in range(5):
                        cat_key_check = f"G{ga_coding[gene_idx]}"
                        if inventory[cat_key_check]:
                            break
                        gene_idx = (gene_idx + 1) % num_cats

                consecutive_fails = 0
                items_since_last_check = 0
                continue
        elif result == "CATEGORY_FAIL":
            gene_idx = (gene_idx + 1) % num_cats
            consecutive_fails += 1
            active_cats_count = len([k for k, v in inventory.items() if len(v) > 0])
            if consecutive_fails >= active_cats_count:
                result = "TRUCK_END"

        if result == "TRUCK_END":
            # 【新增】单车模式：触发换车时立即跳出
            if single_truck_mode:
                global_sys.update_record()
                break

            # 【新增】最大车辆数限制
            if max_trucks is not None and trucks_opened >= max_trucks:
                global_sys.update_record()
                break

            global_sys.update_record()
            rem_dict = {k: len(v) for k, v in inventory.items() if len(v) > 0}
            if not rem_dict:
                break

            next_model = ga_truck_sequence[truck_seq_idx % num_trucks]
            truck_seq_idx += 1
            global_sys.open_new_truck(next_model)
            trucks_opened += 1  # 【新增】计数
            consecutive_fails = 0
            items_since_last_check = 0
            force_fragile = False

            gene_idx = (gene_idx + 1) % num_cats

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
            {"id": i.item_id, "truck_id": i.truck_id, "pos": i.pos, "orient": i.current_orient,
             "orient_map": i.possible_orientations}
            for i in all_items_list if i.is_packed
        ]
        res["history"] = global_sys.history_records
    return res
