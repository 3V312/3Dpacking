import numpy as np
import bisect
from numba import njit

@njit
def get_valid_points_numba(px, py, pz, candidates, h_map, l, w, h, truck_L, truck_W, truck_H):
    """Numba 加速版本的有效极点筛选"""
    valid_indices = []
    
    for idx in candidates:
        x = int(px[idx])
        y = int(py[idx])
        z = int(pz[idx])
        
        # 基本边界检查
        if x + l > truck_L or y + w > truck_W or z + h > truck_H:
            continue
        
        # 检查区域内是否有易碎品标记(-1)和最大高度
        has_fragile = False
        max_h = 0
        
        for i in range(l):
            for j in range(w):
                val = h_map[x + i, y + j]
                if val == -1:
                    has_fragile = True
                    break
                if val > max_h:
                    max_h = val
            if has_fragile:
                break
        
        if has_fragile:
            continue
        
        if max_h <= z:
            valid_indices.append(idx)
    
    return np.array(valid_indices, dtype=np.int64)

def get_valid_points(item, orient, global_sys):
    l, w, h = orient
    truck = global_sys.current_truck

    #约束检查
    if truck.load_weight + item.weight > truck.max_weight:
        return []

    points = global_sys.extreme_points
    if not points:
        return []

    pts_arr = np.array(points)
    px, py, pz = pts_arr[:, 0], pts_arr[:, 1], pts_arr[:, 2]

    mask = (px + l <= truck.L) & (py + w <= truck.W) & (pz + h <= truck.H)
    candidates = np.where(mask)[0]

    if len(candidates) == 0:
        return []

    h_map = global_sys.height_map
    
    # 调用 Numba 加速函数
    valid_indices = get_valid_points_numba(
        px, py, pz, candidates, h_map, 
        l, w, h, truck.L, truck.W, truck.H
    )
    
    return valid_indices.tolist()

def update_max_weight(global_sys):
    h_map = global_sys.height_map
    bottom_area_cm2 = np.count_nonzero(h_map)
    bottom_area_m2 = bottom_area_cm2 / 10000.0
    if bottom_area_m2 == 0: return

    current_weight = global_sys.current_truck.load_weight
    strength_limit = current_weight + (bottom_area_m2 * 500)
    global_sys.max_weight = min(strength_limit, global_sys.current_truck.max_weight)

def renew_extreme_points(global_sys, orient, point):
    x, y, z = point[0], point[1], point[2]
    l, w, h = orient
    truck = global_sys.current_truck
    h_map = global_sys.height_map

    x_end, y_end, z_end = x + l, y + w, z + h

    #删除旧的
    global_sys.extreme_points = [
        p for p in global_sys.extreme_points
        if not (x <= p[0] < x_end and y <= p[1] < y_end and p[2] < z_end)
    ]

    def calc_lh_bh(cx, cy):
        lh = int(h_map[cx - 1, cy]) if cx > 0 else 0
        bh = int(h_map[cx, cy - 1]) if cy > 0 else 0
        return lh, bh

    new_candidates = []

    if x_end < truck.L:
        cz = int(h_map[x_end, y])
        clh, cbh = calc_lh_bh(x_end, y)
        new_candidates.append((x_end, y, cz, clh, cbh))

    if y_end < truck.W:
        cz = int(h_map[x, y_end])
        clh, cbh = calc_lh_bh(x, y_end)
        new_candidates.append((x, y_end, cz, clh, cbh))

    if z_end < truck.H:
        cz = z_end
        clh, cbh = calc_lh_bh(x, y)
        new_candidates.append((x, y, cz, clh, cbh))
    #更新

    for cp in new_candidates:
        cx, cy, cz = cp[0], cp[1], cp[2]
        if (truck.L - cx) < global_sys.min_area or (truck.W - cy) < global_sys.min_area:
            continue
        if cz < int(h_map[cx, cy]):
            continue
        if cp not in global_sys.extreme_points:
            bisect.insort(global_sys.extreme_points, cp, key=lambda p: p[2])

def pack(global_sys, item):
    if not global_sys.extreme_points:
        return "TRUCK_END"

    start_z = min(p[2] for p in global_sys.extreme_points)
    if global_sys.current_truck.load_weight + item.weight > global_sys.max_weight:
        return "TRUCK_END"

    orients = list(item.possible_orientations.keys())
    # np.random.shuffle(orients)  <-- 建议注释掉这行，或者在程序最开头设置 np.random.seed(42)

    best_fit = None

    for orient in orients:
        valid_indices = get_valid_points(item, orient, global_sys)
        if not valid_indices:
            continue

        for idx in valid_indices:
            p = global_sys.extreme_points[idx]
            
            target_z = p[2] + orient[2]
            if target_z == p[3] or target_z == p[4]:
                return packing(global_sys, item, orient, p)

        if best_fit is None:
            best_fit = (orient, global_sys.extreme_points[valid_indices[0]])

    if best_fit:
        # 检查易碎品约束：空车厢时允许放底层
        if item.category == "易碎" and best_fit[1][2] == 0:
            if global_sys.current_truck.load_space == 0:
                return packing(global_sys, item, best_fit[0], best_fit[1])
            return "CATEGORY_FAIL"
        return packing(global_sys, item, best_fit[0], best_fit[1])

    return "CATEGORY_FAIL"

def packing(global_sys, item, orient, point):
    x, y, z = point[0], point[1], point[2]
    l, w, h = orient

    item.is_packed = True
    item.pos = [x, y, z]
    item.current_orient = orient
    item.truck_id = global_sys.current_truck.truck_id

    if item.category == "易碎":
        global_sys.height_map[x : x + l, y : y + w] = -1
    else:
        global_sys.height_map[x : x + l, y : y + w] = z + h

    if item.category == "定向":
        global_sys.oriented_map[x : x + l, y : y + w] = True

    global_sys.current_truck.load_weight += item.weight
    global_sys.current_truck.load_space += (l * w * h)
    
    # 标记高度统计缓存为脏
    global_sys.invalidate_height_stats()

    renew_extreme_points(global_sys, orient, point)

    return "SUCCESS"