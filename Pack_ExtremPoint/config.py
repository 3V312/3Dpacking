TRUCK_CONFIG = {
    1: {
        "model_name": "单节柜",
        "L": 580, "W": 235, "H": 239,
        "max_weight": 7800,  # 32.5m³ * 240
        "cost": 3625
    },
    2: {
        "model_name": "集装箱",
        "L": 1200, "W": 235, "H": 239,
        "max_weight": 16200, # 67.4m³ * 240
        "cost": 2000
    },
    3: {
        "model_name": "超高柜",
        "L": 1200, "W": 235, "H": 269,
        "max_weight": 18200, # 75.8m³ * 240
        "cost": 3900
    },
    4: {
        "model_name": "4.2米箱货",
        "L": 400, "W": 180, "H": 200,
        "max_weight": 4500,  # 14.4m³ * 310
        "cost": 2800
    },
    5: {
        "model_name": "6.2米箱货",
        "L": 590, "W": 190, "H": 190,
        "max_weight": 5100,  # 21.3m³ * 240
        "cost": 4500
    },
    6: {
        "model_name": "6.8米箱货",
        "L": 660, "W": 230, "H": 220,
        "max_weight": 8000,  # 33.4m³ * 240
        "cost": 5000
    },
    7: {
        "model_name": "9.6米箱货",
        "L": 940, "W": 230, "H": 220,
        "max_weight": 11400, # 47.5m³ * 240
        "cost": 6500
    },
    8: {
        "model_name": "17米箱货",
        "L": 1670, "W": 230, "H": 220,
        "max_weight": 20300, # 84.5m³ * 240
        "cost": 11000
    },
    9: {
        "model_name": "4.2低栏板",
        "L": 400, "W": 210, "H": 50,
        "max_weight": 6000,  # 同4.2米标准车型载重
        "cost": 3500
    },
    10: {
        "model_name": "4.2高栏",
        "L": 400, "W": 210, "H": 240,
        "max_weight": 6000,  # 同4.2米标准车型载重
        "cost": 4000
    },
    11: {
        "model_name": "6米8高栏",
        "L": 660, "W": 230, "H": 240,
        "max_weight": 10000, # 同6.8米标准车型载重
        "cost": 5000
    },
    12: {
        "model_name": "6米8低栏板",
        "L": 660, "W": 230, "H": 50,
        "max_weight": 10000, # 同6.8米标准车型载重
        "cost": 4500
    },
    13: {
        "model_name": "9米6高栏",
        "L": 940, "W": 230, "H": 240,
        "max_weight": 12500, # 基于9.6体积等比估算
        "cost": 7000
    },
    14: {
        "model_name": "9米6低栏板",
        "L": 940, "W": 230, "H": 50,
        "max_weight": 12500,
        "cost": 5000
    },
    15: {
        "model_name": "13米高栏",
        "L": 1294, "W": 230, "H": 240,
        "max_weight": 17100, # 71.4m³ * 240
        "cost": 9000
    },
    16: {
        "model_name": "13米高低板",
        "L": 400, "W": 230, "H": 240,
        "max_weight": 17100, # 底盘一致，取同吨位
        "cost": 8800
    }
}

"""
TRUCK_CONFIG = {
    1: {
        "model_name": "轻型厢式货车",
        "L": 420,
        "W": 210,
        "H": 220,
        "max_weight": 6000,
        "cost": 450
    },
    2: {
        "model_name": "中型厢式货车",
        "L": 680,
        "W": 245,
        "H": 250,
        "max_weight": 10000,
        "cost": 700
    }
}
"""

ITEMS_CONFIG = {
    "G1": {
        "category": "标准",
        "dims": (60, 40, 30),
        "weight": 12,
        "count": 1600
    },
    "G2": {
        "category": "标准",
        "dims": (50, 35, 25),
        "weight": 8,
        "count": 2000
    },
    "G3": {
        "category": "易碎",
        "dims": (70, 50, 40),
        "weight": 15,
        "count": 600
    },
    "G4": {
        "category": "定向",
        "dims": (80, 60, 50),
        "weight": 25,
        "count": 800,
        "orientation_constraint": "平"
    },
    "G5": {
        "category": "定向",
        "dims": (40, 40, 60),
        "weight": 18,
        "count": 1000,
        "orientation_constraint": "侧"
    }
}


"""
TRUCK_CONFIG = {
    1: {
        "model_name": "单节柜",
        "L": 580, "W": 235, "H": 239,
        "max_weight": 7800,  # 32.5m³ * 240
        "cost": 3625
    },
    2: {
        "model_name": "集装箱",
        "L": 1200, "W": 235, "H": 239,
        "max_weight": 16200, # 67.4m³ * 240
        "cost": 2000
    },
    3: {
        "model_name": "超高柜",
        "L": 1200, "W": 235, "H": 269,
        "max_weight": 18200, # 75.8m³ * 240
        "cost": 3900
    },
    4: {
        "model_name": "4.2米箱货",
        "L": 400, "W": 180, "H": 200,
        "max_weight": 4500,  # 14.4m³ * 310
        "cost": 2800
    },
    5: {
        "model_name": "6.2米箱货",
        "L": 590, "W": 190, "H": 190,
        "max_weight": 5100,  # 21.3m³ * 240
        "cost": 4500
    },
    6: {
        "model_name": "6.8米箱货",
        "L": 660, "W": 230, "H": 220,
        "max_weight": 8000,  # 33.4m³ * 240
        "cost": 5000
    },
    7: {
        "model_name": "9.6米箱货",
        "L": 940, "W": 230, "H": 220,
        "max_weight": 11400, # 47.5m³ * 240
        "cost": 6500
    },
    8: {
        "model_name": "17米箱货",
        "L": 1670, "W": 230, "H": 220,
        "max_weight": 20300, # 84.5m³ * 240
        "cost": 11000
    },
    9: {
        "model_name": "4.2低栏板",
        "L": 400, "W": 210, "H": 50,
        "max_weight": 6000,  # 同4.2米标准车型载重
        "cost": 3500
    },
    10: {
        "model_name": "4.2高栏",
        "L": 400, "W": 210, "H": 240,
        "max_weight": 6000,  # 同4.2米标准车型载重
        "cost": 4000
    },
    11: {
        "model_name": "6米8高栏",
        "L": 660, "W": 230, "H": 240,
        "max_weight": 10000, # 同6.8米标准车型载重
        "cost": 5000
    },
    12: {
        "model_name": "6米8低栏板",
        "L": 660, "W": 230, "H": 50,
        "max_weight": 10000, # 同6.8米标准车型载重
        "cost": 4500
    },
    13: {
        "model_name": "9米6高栏",
        "L": 940, "W": 230, "H": 240,
        "max_weight": 12500, # 基于9.6体积等比估算
        "cost": 7000
    },
    14: {
        "model_name": "9米6低栏板",
        "L": 940, "W": 230, "H": 50,
        "max_weight": 12500,
        "cost": 5000
    },
    15: {
        "model_name": "13米高栏",
        "L": 1294, "W": 230, "H": 240,
        "max_weight": 17100, # 71.4m³ * 240
        "cost": 9000
    },
    16: {
        "model_name": "13米高低板",
        "L": 400, "W": 230, "H": 240,
        "max_weight": 17100, # 底盘一致，取同吨位
        "cost": 8800
    }
}
ITEMS_CONFIG = {
    "G1": {
        "category": "标准",
        "dims": (60, 40, 30),
        "weight": 12,
        "count": 1600
    },
    "G2": {
        "category": "标准",
        "dims": (50, 35, 25),
        "weight": 8,
        "count": 2000
    },
    "G3": {
        "category": "易碎",
        "dims": (70, 50, 40),
        "weight": 15,
        "count": 600
    },
    "G4": {
        "category": "定向",
        "dims": (80, 60, 50),
        "weight": 25,
        "count": 800,
        "orientation_constraint": "平"
    },
    "G5": {
        "category": "定向",
        "dims": (40, 40, 60),
        "weight": 18,
        "count": 1000,
        "orientation_constraint": "侧"
    },
    "G6": {
        "category": "标准",
        "dims": (35, 24, 31),
        "weight": None,
        "count": None
    },
    "G7": {
        "category": "标准",
        "dims": (32, 27, 38),
        "weight": None,
        "count": None
    },
    "G8": {
        "category": "标准",
        "dims": (35, 35, 40),
        "weight": None,
        "count": None
    },
    "G9": {
        "category": "定向",
        "dims": (32, 32, 38),
        "weight": None,
        "count": None,
        "orientation_constraint": None   # 图片未说明平/侧，可后续补充
    },
    "G10": {
        "category": "标准",
        "dims": (43, 23, 37),
        "weight": None,
        "count": None
    },
    "G11": {
        "category": "标准",
        "dims": (44, 22, 43),
        "weight": None,
        "count": None
    },
    "G12": {
        "category": "标准",
        "dims": (31, 18, 49),
        "weight": None,
        "count": None
    }
}
"""