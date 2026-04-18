import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from Pack_ExtremPoint.config import TRUCK_CONFIG

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def draw_complete_report(structured_data, history=None, pareto_front=None, output_dir=None):
    """
    一站式绘图：生成车辆3D图、收敛曲线和帕累托前沿
    :param structured_data: Analysis.py 返回的报表数据
    :param history: GA 的 res.history 对象（用于画收敛图）
    :param pareto_front: GA 的 res.F 数组（用于画帕累托图）
    :param output_dir: 图片保存路径
    """
    if output_dir is None:
        output_dir = r"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\GA_Plots"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 1. 绘制所有车辆的 3D 装箱图
    _draw_trucks_3d(structured_data, output_dir)

    # 2. 绘制 GA 收敛曲线
    if history:
        _draw_convergence(history, output_dir)

    # 3. 绘制 Pareto 前沿
    if pareto_front is not None and pareto_front.shape[1] >= 2:
        _draw_pareto(pareto_front, output_dir)

def _draw_trucks_3d(structured_data, output_dir):
    color_map = {'G1': 'skyblue', 'G2': 'salmon', 'G3': 'lightgreen', 'G4': 'orange', 'G5': 'plum'}
    print(f">>> 正在绘制 {len(structured_data)} 辆车的 3D 装箱图...")

    for t_id, content in structured_data.items():
        info = content["info"]
        boxes = content["boxes"]
        truck_model = int(info.get("Model", 1))
        
        L = TRUCK_CONFIG[truck_model]["L"]
        W = TRUCK_CONFIG[truck_model]["W"]
        H = TRUCK_CONFIG[truck_model]["H"]

        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection='3d')

        for box in boxes:
            dx, dy, dz = box['Load_L'], box['Load_W'], box['Load_H']
            x0, y0, z0 = box['Start_X'], box['Start_Y'], box['Start_Z']
            x_p, y_p, z_p = L - (x0 + dx), W - (y0 + dy), z0

            v = np.array([
                [x_p, y_p, z_p], [x_p + dx, y_p, z_p], [x_p + dx, y_p + dy, z_p], [x_p, y_p + dy, z_p],
                [x_p, y_p, z_p + dz], [x_p + dx, y_p, z_p + dz], [x_p + dx, y_p + dy, z_p + dz], [x_p, y_p + dy, z_p + dz]
            ])
            faces = [[v[0],v[1],v[2],v[3]], [v[4],v[5],v[6],v[7]], [v[0],v[1],v[5],v[4]], [v[2],v[3],v[7],v[6]], [v[0],v[3],v[7],v[4]], [v[1],v[2],v[6],v[5]]]
            
            cat = str(box['ItemID']).split('_')[0]
            poly = Poly3DCollection(faces, facecolors=color_map.get(cat, 'gray'), linewidths=0.3, edgecolors='black', alpha=0.8)
            ax.add_collection3d(poly)

        ax.set_xlim(0, L); ax.set_ylim(0, W); ax.set_zlim(0, H)
        ax.invert_xaxis(); ax.invert_yaxis()
        ax.set_xlabel('深度 (X)'); ax.set_ylabel('宽度 (Y)'); ax.set_zlabel('高度 (Z)')
        plt.title(f"车辆编号: {t_id} | 车型: {truck_model}\n体积利用率: {info.get('VolUtil', 0):.2%}")
        
        save_path = os.path.join(output_dir, f"Truck_{t_id}_3D.png")
        plt.savefig(save_path, dpi=200); plt.close(fig)

def _draw_convergence(history, output_dir):
    print(">>> 正在绘制收敛曲线...")
    history_f = [h.opt.get("F")[:, 0].min() for h in history]
    plt.figure(figsize=(8, 4))
    plt.plot(range(len(history_f)), history_f, 'b-')
    plt.title("GA 优化收敛曲线"); plt.xlabel("代数 (Generation)"); plt.ylabel("最优目标值 (F1)")
    plt.grid(True, ls='--')
    plt.savefig(os.path.join(output_dir, "Convergence_Curve.png"), dpi=200); plt.close()

def _draw_pareto(pareto_front, output_dir):
    print(">>> 正在绘制 Pareto 前沿...")
    plt.figure(figsize=(7, 5))
    plt.scatter(pareto_front[:, 0], pareto_front[:, 1], edgecolors="r", facecolors="none")
    plt.title("Pareto 最优解集"); plt.xlabel("目标 1: 成本/车辆数"); plt.ylabel("目标 2: -体积利用率")
    plt.savefig(os.path.join(output_dir, "Pareto_Front.png"), dpi=200); plt.close()
