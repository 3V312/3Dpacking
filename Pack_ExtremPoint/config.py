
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

ITEMS_CONFIG = {
    "G1": {
        "category": "标准",
        "dims": (60, 40, 30),
        "weight": 12,
        "count": 800
    },
    "G2": {
        "category": "标准",
        "dims": (50, 35, 25),
        "weight": 8,
        "count": 1000
    },
    "G3": {
        "category": "易碎",
        "dims": (70, 50, 40),
        "weight": 15,
        "count": 300
    },
    "G4": {
        "category": "定向",
        "dims": (80, 60, 50),
        "weight": 25,
        "count": 400,
        "orientation_constraint": "平"
    },
    "G5": {
        "category": "定向",
        "dims": (40, 40, 60),
        "weight": 18,
        "count": 500,
        "orientation_constraint": "侧"
    }
}