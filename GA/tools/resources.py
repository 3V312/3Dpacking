import numpy as np
from pymoo.core.mutation import Mutation


class HybridMutation(Mutation):
    def __init__(self, prob_item=0.2, prob_truck=0.3, n_items=50, n_trucks=10,
                 item_range=(1, 6), truck_range=(1, 3)):
        super().__init__()
        self.prob_item = prob_item
        self.prob_truck = prob_truck
        self.n_items = n_items
        self.n_trucks = n_trucks
        self.item_min, self.item_max = item_range
        self.truck_min, self.truck_max = truck_range

    def _do(self, problem, X, **kwargs):
        X = X.copy()
        n_rows = X.shape[0]

        mask_item = np.random.random((n_rows, self.n_items)) < self.prob_item
        random_items = np.random.randint(self.item_min, self.item_max, size=(n_rows, self.n_items))
        X[:, :self.n_items][mask_item] = random_items[mask_item]

        mask_truck = np.random.random((n_rows, self.n_trucks)) < self.prob_truck
        random_trucks = np.random.randint(self.truck_min, self.truck_max, size=(n_rows, self.n_trucks))
        X[:, self.n_items:][mask_truck] = random_trucks[mask_truck]

        return X


def create_ga_algorithm(pop_size=100, sampling=None, prob_crossover=0.85,
                       prob_item=0.2, prob_truck=0.3, **mutation_kwargs):
    from pymoo.algorithms.soo.nonconvex.ga import GA
    from pymoo.operators.selection.tournament import TournamentSelection
    from pymoo.algorithms.soo.nonconvex.ga import comp_by_cv_and_fitness
    from pymoo.operators.crossover.pntx import TwoPointCrossover

    if sampling is None:
        from GA.tools.Fitness import ValidItemSampling
        sampling = ValidItemSampling()

    return GA(
        pop_size=pop_size,
        sampling=sampling,
        selection=TournamentSelection(func_comp=comp_by_cv_and_fitness, pressure=2),
        crossover=TwoPointCrossover(prob=prob_crossover),
        mutation=HybridMutation(prob_item=prob_item, prob_truck=prob_truck, **mutation_kwargs),
        eliminate_duplicates=False
    )


def run_ga_with_pool(problem, algorithm, n_gen, n_jobs=4, seed=1, save_history=True, verbose=False):
    from pathos.multiprocessing import ProcessingPool as Pool
    from pymoo.optimize import minimize

    with Pool(n_jobs) as pool:
        problem.elementwise_runner = lambda f, args: pool.map(f, args)
        res = minimize(problem, algorithm, ('n_gen', n_gen), seed=seed,
                      save_history=save_history, verbose=verbose)
    return res


def calc_truck_statistics(history_records):
    if not history_records or not isinstance(history_records, list):
        return {
            'avg_vol_util': 0,
            'avg_weight_util': 0,
            'max_vol_util': 0,
            'min_vol_util': 0,
            'truck_details': []
        }

    valid_records = [rec for rec in history_records
                    if isinstance(rec, (list, tuple)) and len(rec) >= 4 and rec[2] > 0]

    if not valid_records:
        return {
            'avg_vol_util': 0,
            'avg_weight_util': 0,
            'max_vol_util': 0,
            'min_vol_util': 0,
            'truck_details': []
        }

    vol_utils = [r[2] for r in valid_records]
    weight_utils = [r[3] for r in valid_records]

    truck_details = [{
        'truck_id': rec[0],
        'type': rec[1],
        'vol_util': rec[2],
        'weight_util': rec[3]
    } for rec in valid_records]

    return {
        'avg_vol_util': float(np.mean(vol_utils)),
        'avg_weight_util': float(np.mean(weight_utils)),
        'max_vol_util': float(np.max(vol_utils)),
        'min_vol_util': float(np.min(vol_utils)),
        'truck_details': truck_details
    }


def extract_history_f_values(res_history):
    history_f = []
    for h in res_history:
        if h.opt is not None and h.opt.get("F") is not None:
            f_val = h.opt.get("F")[0]
            try:
                history_f.append(float(np.asarray(f_val).item()))
            except (ValueError, TypeError):
                history_f.append(float(f_val))
    return history_f


def save_sensitivity_excel(df, export_cols, timestamp, output_dir=r"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result",
                          sheet_name='汇总分析', config_info=None, detail_data=None):
    import pandas as pd
    from datetime import datetime

    csv_path = rf"{output_dir}\Sensitivity_Data_{timestamp}.csv"
    df[export_cols].to_csv(csv_path, index=False, encoding='utf-8-sig')

    excel_path = rf"{output_dir}\Sensitivity_Report_{timestamp}.xlsx"
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        summary_df = df[export_cols].copy()
        summary_df.to_excel(writer, sheet_name=sheet_name, index=False)

        if config_info is not None:
            config_df = pd.DataFrame(config_info, columns=['配置项', '值'])
            config_df.to_excel(writer, sheet_name='实验配置', index=False)

        if detail_data and '_truck_details' in df.columns:
            all_details = []
            for _, row in df.iterrows():
                if row['_truck_details']:
                    for truck in row['_truck_details']:
                        truck['比例倍数'] = row['Ratio']
                        all_details.append(truck)
            if all_details:
                detail_df = pd.DataFrame(all_details).rename(columns={
                    'truck_id': '车辆ID', 'type': '车型', 'vol_util': '体积利用率',
                    'weight_util': '重量利用率'
                })
                detail_df.to_excel(writer, sheet_name='车辆装载明细', index=False)

        raw_df = df.drop(columns=['_truck_details', 'History_F'], errors='ignore')
        raw_df.to_excel(writer, sheet_name='原始数据', index=False)

    return csv_path, excel_path


def plot_and_save(x, y, xlabel, ylabel, title, save_path, color='#264653',
                 figsize=(10, 6), marker='o', markersize=8, grid=True,
                 xticks=None, text_labels=True, log_scale=False, ylim=None):
    import matplotlib.pyplot as plt

    plt.figure(figsize=figsize)
    plt.plot(x, y, f'{marker}-', color=color, markersize=markersize, zorder=3)

    if log_scale:
        plt.yscale('log')

    if text_labels and len(x) <= 20:
        for x_val, y_val in zip(x, y):
            offset = y_val * 0.05 if y_val != 0 else 50
            plt.text(x_val, y_val + offset, f'{y_val:.0f}',
                    ha='center', va='bottom', fontsize=8)

    plt.xlabel(xlabel, fontsize=12, fontweight='bold')
    plt.ylabel(ylabel, fontsize=12, fontweight='bold')
    plt.title(title, fontsize=14, fontweight='bold')

    if grid:
        plt.grid(True, linestyle='--', alpha=0.6)

    if xticks is not None:
        plt.xticks(xticks)

    if ylim:
        plt.ylim(ylim)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    return save_path


def plot_dual_axis(x, y1, y2, label1, label2, xlabel, ylabel_left, ylabel_right,
                  title, save_path, color1='#E76F51', color2='#2A9D8F', figsize=(10, 6)):
    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize=figsize)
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
    return save_path


def plot_bar_comparison(x, data_list, labels, colors, xlabel, ylabel, title, save_path,
                       figsize=(8, 5), rotation=0, value_labels=True):
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=figsize)
    width = 0.35
    n_groups = len(data_list)

    rects = []
    for i, (data, color, label) in enumerate(zip(data_list, colors, labels)):
        offset = width * (i - (n_groups - 1) / 2)
        rect = ax.bar(x + offset, data, width, label=label, color=color)
        rects.append(rect)

    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    if rotation:
        ax.set_xticklabels([str(v) + 'x' for v in x], rotation=rotation)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.6)

    if value_labels:
        for rect_group in rects:
            for rect in rect_group:
                height = rect.get_height()
                ax.text(rect.get_x() + rect.get_width()/2., height + 0.2,
                       f'{height:.1f}%', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    return save_path


def run_sensitivity_loop(ratios, task_func, original_config, pkg_config_module,
                        progress_prefix="灵敏度分析"):
    import copy

    results = []
    total = len(ratios)

    try:
        for idx, ratio in enumerate(ratios):
            print(f"\n>>> [{progress_prefix} {idx+1}/{total}] 正在处理: 比例 {ratio}x", flush=True)

            result = task_func(ratio)

            if result:
                results.append(result)
                print(f">>> [完成] 比例 {ratio}x 运行结束", flush=True)
            else:
                print(f">>> [失败] 比例 {ratio}x 未找到可行解", flush=True)
    finally:
        pkg_config_module.ITEMS_CONFIG = original_config

    return results


def format_summary_table(df, columns_format):
    print("\n" + "=" * 70)
    header = " | ".join([f"{col:<{width}}" for col, width in columns_format])
    print(header)
    print("-" * 70)

    for _, row in df.iterrows():
        values = [f"{row[col]:<{width}}" if isinstance(row[col], (int, float))
                 else f"{str(row[col]):<{width}}" for col, width in columns_format]
        print(" | ".join(values))

    print("=" * 70)