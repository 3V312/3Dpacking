import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from Pack_ExtremPoint.config import TRUCK_CONFIG
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def draw_report(structured_data, history=None, pareto_front=None, output_dir=None):
    if output_dir is None:
        output_dir = r"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\GA_Plots"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    draw_trucks_3d(structured_data, output_dir)
    if history:
        draw_convergence(history, output_dir)
    if pareto_front is not None and pareto_front.shape[1] >= 2:
        draw_pareto(pareto_front, output_dir)

def draw_trucks_3d(structured_data, output_dir):
    color_map = {'G1': 'skyblue', 'G2': 'salmon', 'G3': 'lightgreen', 'G4': 'orange', 'G5': 'plum'}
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

def draw_convergence(history, output_dir):
    history_f = [h.opt.get("F")[:, 0].min() for h in history]
    plt.figure(figsize=(8, 4))
    plt.plot(range(len(history_f)), history_f, 'b-')
    plt.title("GA 优化收敛曲线"); plt.xlabel("代数 (Generation)"); plt.ylabel("最优目标值 (F1)")
    plt.grid(True, ls='--')
    plt.savefig(os.path.join(output_dir, "Convergence_Curve.png"), dpi=200); plt.close()

def draw_pareto(pareto_front, output_dir):
    plt.figure(figsize=(7, 5))
    plt.scatter(pareto_front[:, 0], pareto_front[:, 1], edgecolors="r", facecolors="none")
    plt.title("Pareto 最优解集"); plt.xlabel("目标 1: 成本/车辆数"); plt.ylabel("目标 2: -体积利用率")
    plt.savefig(os.path.join(output_dir, "Pareto_Front.png"), dpi=200); plt.close()


def draw_pareto_front_scatter(vol_range, weight_range, truck_type, timestamp, output_dir):
    vol_min, vol_max = vol_range.min(), vol_range.max()
    weight_min, weight_max = weight_range.min(), weight_range.max()
    vol_margin = (vol_max - vol_min) * 0.05 if vol_max > vol_min else 0.5
    weight_margin = (weight_max - weight_min) * 0.05 if weight_max > weight_min else 0.5
    
    plt.figure(figsize=(10, 7))
    plt.scatter(vol_range, weight_range, c='red', s=100, 
               edgecolors='darkred', linewidths=2, alpha=0.7, zorder=5)
    
    import matplotlib.ticker as ticker
    ax = plt.gca()
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
    ax.set_xlim(vol_min - vol_margin, vol_max + vol_margin)
    ax.set_ylim(weight_min - weight_margin, weight_max + weight_margin)
    ax.grid(True, linestyle='--', alpha=0.6, which='both')
    ax.minorticks_on()
    ax.grid(which='minor', linestyle=':', alpha=0.3)
    
    ax.set_xlabel('体积利用率 (%)', fontsize=13, fontweight='bold')
    ax.set_ylabel('重量利用率 (%)', fontsize=13, fontweight='bold')
    ax.set_title(f'Pareto 最优前沿 (车型: {truck_type})\nNSGA-II 双目标优化',
                fontsize=14, fontweight='bold')
    
    best_vol_idx = np.argmax(vol_range)
    best_weight_idx = np.argmax(weight_range)
    
    plt.annotate(f'最高体积: {vol_range[best_vol_idx]:.2f}%',
                xy=(vol_range[best_vol_idx], weight_range[best_vol_idx]),
                xytext=(10, 10), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'),
                fontsize=9)
    
    plt.annotate(f'最高重量: {weight_range[best_weight_idx]:.2f}%',
                xy=(vol_range[best_weight_idx], weight_range[best_weight_idx]),
                xytext=(10, -20), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.5', fc='lightblue', alpha=0.7),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'),
                fontsize=9)
    
    for i, (vol, weight) in enumerate(zip(vol_range, weight_range)):
        plt.annotate(f'{i+1}', xy=(vol, weight), xytext=(5, 5),
                    textcoords='offset points', fontsize=7, color='darkred',
                    bbox=dict(boxstyle='circle,pad=0.3', fc='white', alpha=0.7))
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, f"Pareto_Front_{truck_type}_{timestamp}.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Pareto前沿图已保存: {save_path}")
    plt.show()
    return save_path


def draw_convergence_curve(history_f, final_cost, mode, n_gen, timestamp, output_dir):
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(history_f) + 1), history_f, 'b-', linewidth=2, label='最优适应度')
    plt.axhline(y=final_cost, color='r', linestyle='--', alpha=0.7, label=f'最终最优: {final_cost:.0f}')
    plt.scatter([len(history_f)], [final_cost], color='red', s=100, zorder=5)
    plt.text(len(history_f), final_cost + 50, f'{final_cost:.0f}', ha='left', fontsize=10)
    plt.scatter([1], [history_f[0]], color='green', s=100, zorder=5)
    plt.text(1, history_f[0] + 50, f'{history_f[0]:.0f}', ha='right', fontsize=10)
    
    plt.title(f"GA 优化收敛曲线 ({mode}) - {n_gen}代", fontsize=14, fontweight='bold')
    plt.xlabel("进化代数", fontsize=12)
    plt.ylabel("最优目标值（运输成本）", fontsize=12)
    plt.legend(loc='upper right', fontsize=11)
    plt.grid(True, ls='--', alpha=0.6)
    plt.xlim(1, len(history_f))
    
    y_margin = (max(history_f) - min(history_f)) * 0.1
    plt.ylim(min(history_f) - y_margin, max(history_f) + y_margin)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, f"Convergence_{mode}_{timestamp}.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ 收敛曲线已保存: {save_path}")
    plt.show()
    return save_path


def draw_sensitivity_line(x, y, xlabel, ylabel, title, save_path, color='#264653', 
                         marker='o', markersize=8, xticks=None, log_scale=False):
    plt.figure(figsize=(10, 6))
    plt.plot(x, y, f'{marker}-', color=color, markersize=markersize, zorder=3)
    
    if log_scale:
        plt.yscale('log')
    
    if xticks is not None:
        plt.xticks(xticks)
    
    plt.xlabel(xlabel, fontsize=12, fontweight='bold')
    plt.ylabel(ylabel, fontsize=12, fontweight='bold')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.6, zorder=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ 图表已保存: {save_path}")
    return save_path


def draw_sensitivity_dual_axis(x, y1, y2, label1, label2, xlabel, ylabel_left, ylabel_right,
                              title, save_path, color1='#E76F51', color2='#2A9D8F'):
    fig, ax1 = plt.subplots(figsize=(10, 6))
    line1 = ax1.plot(x, y1, '^-', color=color1, markersize=8, label=label1, zorder=3)
    ax1.set_xlabel(xlabel, fontsize=12, fontweight='bold')
    ax1.set_ylabel(ylabel_left, fontsize=12, fontweight='bold', color=color1)
    ax1.tick_params(axis='y', labelcolor=color1)
    
    ax2 = ax1.twinx()
    line2 = ax2.plot(x, y2, 'D-', color=color2, markersize=7, label=label2, zorder=3)
    ax2.set_ylabel(ylabel_right, fontsize=12, fontweight='bold')
    
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left', fontsize=10)
    
    plt.title(title, fontsize=14, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.6, zorder=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ 图表已保存: {save_path}")
    return save_path


def draw_time_serie(x, y_mean, y_std, xlabel, ylabel, title, save_path, 
                               color='#2E86AB', marker='o', show_labels=True, time_unit='s'):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, y_mean, f'{marker}-', color=color, markersize=8, label='平均时间', zorder=3)
    ax.fill_between(x, y_mean - y_std, y_mean + y_std, alpha=0.2, color=color)
    
    y_min = max(0, y_mean.min() - y_std.max())
    y_max = y_mean.max() + y_std.max()
    y_margin = (y_max - y_min) * 0.15
    ax.set_ylim(y_min - y_margin, y_max + y_margin)
    
    if show_labels:
        for i, (xi, yi) in enumerate(zip(x, y_mean)):
            if i % 2 == 0:
                unit_char = time_unit.split()[0][0] if time_unit else ''
                ax.text(xi, yi + y_margin * 0.3, f'{yi:.2f}{unit_char}', 
                       ha='center', va='bottom', fontsize=8)
    
    ax.set_xlabel(xlabel, fontsize=12, fontweight='bold')
    ax.set_ylabel(f'{ylabel}（{time_unit}）', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.6, zorder=0)
    ax.set_xticks(x)
    ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ 图表已保存: {save_path}")
    return save_path


def draw_time_complexity(x_items, y_time, xlabel, ylabel, title, save_path, color='#A23B72'):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_items, y_time, 's-', color=color, markersize=7, label='平均时间', zorder=3)
    
    if len(x_items) > 2:
        coeffs = np.polyfit(x_items, y_time, 2)
        trend_line = np.polyval(coeffs, x_items)
        ax.plot(x_items, trend_line, '--', color='gray', linewidth=1.5, 
                label='二次拟合趋势', alpha=0.7)
    
    y_min = max(0, y_time.min())
    y_max = y_time.max()
    y_margin = (y_max - y_min) * 0.15
    ax.set_ylim(y_min - y_margin, y_max + y_margin)
    
    ax.set_xlabel(xlabel, fontsize=12, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.6, zorder=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ 图表已保存: {save_path}")
    return save_path


def draw_loglog_complexity(x_items, y_time, ref_n, ref_n2, xlabel, ylabel, title, save_path):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.loglog(x_items, y_time, '^-', color='#F18F01', markersize=8, label='实测数据', zorder=3)
    ax.loglog(x_items, ref_n, ':', color='green', linewidth=1.5, label='线性增长', alpha=0.7)
    ax.loglog(x_items, ref_n2, ':', color='red', linewidth=1.5, label='平方增长', alpha=0.7)
    
    ax.set_xlabel(xlabel, fontsize=12, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.6, which='both', zorder=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ 图表已保存: {save_path}")
    return save_path


def draw_multi_convergence(df_history, ratios, colors, xlabel, ylabel, title, save_path):
    plt.figure(figsize=(10, 6))
    labels = []
    max_gen = 0
    
    for i, r in enumerate(ratios):
        row = df_history.iloc[i]
        if 'History_F' in row and len(row['History_F']) > 0:
            final_val = row['History_F'][-1] if row['History_F'] else 0
            labels.append(f"{r}x (收敛值: {final_val:.0f})")
            
            history_data = row['History_F'][1:] if len(row['History_F']) > 20 else row['History_F']
            generations = range(1, len(history_data) + 1)
            plt.plot(generations, history_data, label=labels[-1], 
                    color=colors[i], linewidth=2, marker='o', markersize=4)
            max_gen = max(max_gen, len(history_data))
    
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=13)
    plt.legend(title="易碎品比例", loc='upper right', fontsize=9)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.xlim(1, max_gen)
    
    all_history_vals = []
    for row in df_history.itertuples():
        if hasattr(row, 'History_F') and len(row.History_F) > 0:
            vals = row.History_F[1:] if len(row.History_F) > 20 else row.History_F
            all_history_vals.extend(vals)
    
    if all_history_vals:
        h_min, h_max = min(all_history_vals), max(all_history_vals)
        margin = (h_max - h_min) * 0.05
        plt.ylim(h_min - margin, h_max + margin)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ 图表已保存: {save_path}")
    return save_path


def draw_utilization_comparison(x, vol_data, weight_data, ratios, title, save_path, 
                                show_axis_break=True):
    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.35
    x_pos = np.arange(len(x))
    
    rects1 = ax.bar(x_pos - width/2, vol_data, width, label='体积利用率', color='#457B9D')
    rects2 = ax.bar(x_pos + width/2, weight_data, width, label='重量利用率', color='#1D3557')
    
    ax.set_ylabel('利用率 (%)')
    ax.set_title(title)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(r) + 'x' for r in ratios])
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    
    if show_axis_break:
        all_vals = np.concatenate([vol_data, weight_data])
        val_min, val_max = all_vals.min(), all_vals.max()
        val_range = val_max - val_min
        if val_range < 5:
            bottom_limit = max(0, val_min - 1)
            top_limit = val_max + 2
            ax.set_ylim(bottom_limit, top_limit)
            ax.axhline(y=bottom_limit, color='red', linestyle=':', linewidth=1, alpha=0.5)
            ax.text(0, bottom_limit - 0.3, '纵轴已截断以突出差异', fontsize=8, color='red')
    
    for rect_group in [rects1, rects2]:
        for rect in rect_group:
            height = rect.get_height()
            ax.text(rect.get_x() + rect.get_width()/2., height + 0.2,
                   f'{height:.1f}%', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ 图表已保存: {save_path}")
    return save_path
