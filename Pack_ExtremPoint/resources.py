import numpy as np
from Pack_ExtremPoint.config import TRUCK_CONFIG

class Item:
    def __init__(self, item_id, l, w, h, weight, category, orientation_constraint=None):
        self.item_id = item_id
        self.truck_id = -1
        self.category = category
        self.weight = weight
        self.dims = (l, w, h)
        self.orientation_constraint = orientation_constraint
        # 初始状态
        self.is_packed = False
        self.pos = [-1, -1, -1]
        # 预设朝向
        self.possible_orientations = self._gen_orientations()
        self.current_orient = None

    def _gen_orientations(self):
        l, w, h = self.dims
        if self.category == "定向":
            match self.orientation_constraint:
                case "平":
                    return {(l, w, h): "平正", (w, l, h): "平侧"}
                case "侧":
                    return {(l, h, w): "侧正", (h, l, w): "侧侧"}
                case "立":
                    return {(w, h, l): "立正", (h, w, l): "立侧"}
                case _:
                    return {(l, w, h): "定向"}
        else:
            orientations = {
                (l, w, h): "平正",
                (w, l, h): "平侧",
                (l, h, w): "侧正",
                (h, l, w): "侧侧",
                (w, h, l): "立正",
                (h, w, l): "立侧"
            }
            return orientations

"""
车类
"""
class Truck:
    def __init__(self, model, l, w, h, max_weight, cost):
        self.truck_id = 0
        self.model = model
        self.L = l
        self.W = w
        self.H = h
        self.load_space=0
        self.load_weight = 0
        self.max_val=l*w*h
        self.max_weight = max_weight
        self.cost = cost


class GlobalClass:
    def __init__(self, truck_specs_list, items_list,min_area):

        #货
        self.all_items = items_list
        #地图
        self.height_map = None
        self.oriented_map = None

        #车辆
        self.current_truck = None
        self.extreme_points = [(0, 0, 0, 0, 0)]
        #限制
        self.max_weight = 0  # kg,得到底层面积后更新，小于当前车载荷
        self.min_area=min_area
        #历史记录
        self.total_cost = 0
        self.total_truck_count = 0
        self.history_records = []
        
        # 高度图统计缓存（新增）
        self._cached_avg_height = 0.0
        self._cached_max_height = 0
        self._stats_dirty = True

    def update_height_stats(self):
        """更新高度图统计缓存（仅在标记为脏时重新计算）"""
        if not self._stats_dirty or self.height_map is None:
            return
        
        h_map = self.height_map
        occupied_mask = h_map > 0
        self._cached_avg_height = float(h_map[occupied_mask].mean()) if np.any(occupied_mask) else 0.0
        
        valid_map = h_map[h_map >= 0]
        self._cached_max_height = int(np.max(valid_map)) if valid_map.size > 0 else 0
        
        self._stats_dirty = False
    
    def invalidate_height_stats(self):
        """标记统计缓存为脏（装箱后调用）"""
        self._stats_dirty = True
    
    @property
    def cached_avg_height(self):
        """获取缓存的平均高度（自动更新）"""
        self.update_height_stats()
        return self._cached_avg_height
    
    @property
    def cached_max_height(self):
        """获取缓存的最大高度（自动更新）"""
        self.update_height_stats()
        return self._cached_max_height

    def open_new_truck(self, truck_model):
        t_cfg = TRUCK_CONFIG[truck_model]
        self.current_truck = Truck(
            model=truck_model,
            l=t_cfg["L"],
            w=t_cfg["W"],
            h=t_cfg["H"],
            max_weight=t_cfg["max_weight"],
            cost=t_cfg["cost"]
        )

        self.total_truck_count += 1
        self.current_truck.truck_id = self.total_truck_count

        self.height_map = np.zeros((self.current_truck.L, self.current_truck.W), dtype=np.int16)
        self.oriented_map = np.zeros((self.current_truck.L, self.current_truck.W), dtype=bool)

        self.current_truck.load_weight = 0
        self.current_truck.load_space = 0
        self.max_weight = self.current_truck.max_weight

        self.extreme_points = [(0, 0, 0, 0 , 0)]
        self.total_cost += self.current_truck.cost
        
        # 新车厢时重置统计缓存（新增）
        self._cached_avg_height = 0.0
        self._cached_max_height = 0
        self._stats_dirty = False

        new_record = [self.current_truck.truck_id, truck_model, 0.0, 0.0]
        self.history_records.append(new_record)

    def update_record(self):
        if not self.current_truck:
            return

        #计算
        truck_volume = self.current_truck.L * self.current_truck.W * self.current_truck.H
        used_volume = self.current_truck.load_space
        volume_ratio = used_volume / truck_volume if truck_volume > 0 else 0.0

        weight_ratio = self.current_truck.load_weight / self.current_truck.max_weight if self.current_truck.max_weight > 0 else 0.0

        # 更新
        found = False
        for record in reversed(self.history_records):
            if record[0] == self.current_truck.truck_id:
                record[2] = round(volume_ratio, 4)
                record[3] = round(weight_ratio, 4)
                found = True
                break
        if not found:
            self.history_records.append([
                self.current_truck.truck_id,
                self.current_truck.model,
                round(volume_ratio, 4),
                round(weight_ratio, 4)
            ])


