import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
import copy
import gc
# 【新增】用于生成更美观的 Excel 报表
try:
    from openpyxl.styles import Font, Alignment, PatternFill
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False

# 【关键】设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.optimize import minimize
from pymoo.operators.selection.tournament import TournamentSelection
from pymoo.algorithms.soo.nonconvex.ga import comp_by_cv_and_fitness
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.core.mutation import Mutation
from pathos.multiprocessing import ProcessingPool as Pool

from Pack_ExtremPoint import config as pkg_config
from Fitness import PackingProblem, ValidItemSampling


class HybridMutation(Mutation):
    """全离散混合变异：货物和车辆均采用高效的随机替换"""
    def __init__(self, prob_item=0.2, prob_truck=0.3):
        super().__init__()
        self.prob_item = prob_item
        self.prob_truck = prob_truck

    def _do(self, problem, X, **kwargs):
        X = X.copy()
        n_rows, n_cols = X.shape

        # 1. 货物基因（前50位）：在 [1, 5] 范围内随机替换
        mask_item = np.random.random((n_rows, 50)) < self.prob_item
        random_items = np.random.randint(1, 6, size=(n_rows, 50))
        X[:, :50][mask_item] = random_items[mask_item]

        # 2. 车辆基因（后10位）：在 [1, 2] 范围内随机替换
        mask_truck = np.random.random((n_rows, 10)) < self.prob_truck
        random_trucks = np.random.randint(1, 3, size=(n_rows, 10))
        X[:, 50:][mask_truck] = random_trucks[mask_truck]
        
        return X


def run_sensitivity_task(mode="min_cost", n_jobs=8, n_gen=15, g3_ratio=1.0):
    original_count = 300
    new_g3_count = int(original_count * g3_ratio)
    
    # 【关键修复】保持总数恒定：从其他所有货物（G1/G2/G4/G5）按原始比例扣除
    diff = new_g3_count - original_count
    
    # 备份原始配置
    original_config = copy.deepcopy(pkg_config.ITEMS_CONFIG)
    
    try:
        # 动态修改全局配置
        pkg_config.ITEMS_CONFIG["G3"]["count"] = new_g3_count
        
        # 【核心逻辑】计算其他货物的原始总数和各自占比
        other_categories = ["G1", "G2", "G4", "G5"]
        original_other_total = sum(pkg_config.ITEMS_CONFIG[cat]["count"] for cat in other_categories)
        
        # 按比例分配差值到每个类别
        for cat in other_categories:
            original_cat_count = original_config[cat]["count"]
            # 该类别在其他货物中的占比
            ratio = original_cat_count / original_other_total
            # 按比例承担差值（向下取整避免小数误差）
            adjustment = int(diff * ratio)
            new_count = original_cat_count - adjustment
            pkg_config.ITEMS_CONFIG[cat]["count"] = max(0, new_count)  # 确保非负
        
        # 【调试输出】显示调整后的各类货物数量
        adjusted_info = ", ".join([f"{cat}: {pkg_config.ITEMS_CONFIG[cat]['count']}" for cat in other_categories])
        print(f">>> [灵敏度分析] 易碎品比例: {g3_ratio}x | G3: {new_g3_count} | {adjusted_info}")

        # 【修复】使用 with 语句确保进程池在每次调用后彻底销毁并释放资源
        with Pool(n_jobs) as pool:
            my_runner = lambda f, args: pool.map(f, args)
            
            problem = PackingProblem(mode=mode, fixed_model=None)
            problem.elementwise_runner = my_runner

            algorithm = GA(
                pop_size=100,
                sampling=ValidItemSampling(),
                selection=TournamentSelection(func_comp=comp_by_cv_and_fitness, pressure=2),
                crossover=TwoPointCrossover(prob=0.85),
                mutation=HybridMutation(prob_item=0.2, prob_truck=0.3),
                eliminate_duplicates=False
            )

            # 执行优化
            res = minimize(problem, algorithm, ('n_gen', n_gen), seed=1, save_history=True, verbose=False)
            
            # with 语句块结束时会自动执行 pool.close() 和 pool.join()

        final_metrics = {}
        if res.X is not None:
            detailed_result = problem.get_detailed_result(res.X)
            history_records = detailed_result.get("history", [])
            
            # 【数据验证】检查 history_records 结构是否符合预期
            # 期望结构: [truck_id, model, vol_util, weight_util]
            valid_records = []
            if history_records and isinstance(history_records, list):
                for rec in history_records:
                    if isinstance(rec, (list, tuple)) and len(rec) >= 4:
                        valid_records.append(rec)
            
            # 【修复 1】从 valid_records 中提取利用率指标
            if valid_records:
                vol_utils = [r[2] for r in valid_records]
                weight_utils = [r[3] for r in valid_records]
                
                final_avg_vol = float(np.mean(vol_utils))
                max_vol = float(np.max(vol_utils))
                min_vol = float(np.min(vol_utils))
                final_avg_weight = float(np.mean(weight_utils))
                
                # 【关键修复】构建真实的 _truck_details 数据
                truck_details = []
                for rec in valid_records:
                    truck_details.append({
                        'truck_id': rec[0],
                        'type': rec[1],
                        'vol_util': rec[2],
                        'weight_util': rec[3]
                    })
            else:
                final_avg_vol = max_vol = min_vol = final_avg_weight = 0
                truck_details = []

            total_items = sum(pkg_config.ITEMS_CONFIG[g]['count'] for g in pkg_config.ITEMS_CONFIG)
            
            # 【关键修复】确保历史记录完整提取
            history_f_values = []
            for h in res.history:
                if h.opt is not None and h.opt.get("F") is not None:
                    # 【修复】确保转换为纯数值,而不是数组
                    f_val = h.opt.get("F")[0]
                    # 使用 np.float64().item() 安全提取标量值
                    try:
                        history_f_values.append(float(np.asarray(f_val).item()))
                    except (ValueError, TypeError):
                        history_f_values.append(float(f_val))
            
            # 【修复 2】统一成本数据源：优先使用 GA 记录的最优值，确保图表与数据一致
            # 注意：这可能与重新计算的 detailed_result["total_cost"] 略有差异（因修复函数的随机性）
            ga_best_cost = float(np.asarray(history_f_values[-1]).item()) if history_f_values else 0.0
            
            # 【数据一致性说明】如需使用精确的装箱计算结果，可使用以下代码：
            # precise_cost = float(detailed_result.get("total_cost", ga_best_cost))
            # 但需注意：detailed_result 可能因随机因素与 GA 评估值不完全一致
            
            final_metrics = {
                "Ratio": float(g3_ratio),
                "G3_Count": int(new_g3_count),
                "Total_Cost": float(ga_best_cost),  # 使用 GA 记录的最优值
                "Real_Trucks": int(detailed_result.get("total_trucks", 0)),
                "Avg_Vol_Util": float(final_avg_vol),
                "Max_Vol_Util": float(max_vol),
                "Min_Vol_Util": float(min_vol),
                "Avg_Weight_Util": float(final_avg_weight),
                "Cost_Per_Item": float(ga_best_cost / total_items) if total_items > 0 else 0.0,
                "History_F": [float(np.asarray(v).item()) for v in history_f_values],
                "_truck_details": truck_details  # 【核心修复】填充真实的车辆明细数据
            }
        return final_metrics

    except Exception as e:
        print(f"!!! 运行出错 (Ratio {g3_ratio}): {str(e)}")
        return None
    finally:
        # 【关键】无论成功失败，都恢复配置并清理内存
        pkg_config.ITEMS_CONFIG = original_config
        gc.collect()


if __name__ == "__main__":
    ratios = [0.5, 0.75, 1.0, 1.25, 1.5]
    results_summary = []
    total = len(ratios)
    
    for idx, r in enumerate(ratios):
        print(f"\n>>> [进度 {idx+1}/{total}] 正在处理: 易碎品比例 {r}x", flush=True)
        data = run_sensitivity_task(mode="min_cost", n_jobs=8, n_gen=20, g3_ratio=r)
        
        if data:
            results_summary.append(data)
            print(f">>> [完成] 比例 {r}x 运行结束，成本: {data['Total_Cost']}", flush=True)
        else:
            print(f">>> [失败] 比例 {r}x 未找到可行解", flush=True)

    if results_summary:
        df = pd.DataFrame(results_summary)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        
        # --- 1. 导出精简版 CSV (用于快速查看) ---
        csv_path = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\Sensitivity_Data_{timestamp}.csv"
        export_cols = ['Ratio', 'G3_Count', 'Total_Cost', 'Real_Trucks', 'Avg_Vol_Util', 'Max_Vol_Util', 'Cost_Per_Item']
        df[export_cols].to_csv(csv_path, index=False)

        # --- 2. 导出专业版 Excel (包含多 Sheet 和格式化) ---
        excel_path = rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\Sensitivity_Report_{timestamp}.xlsx"
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            # Sheet 1: 汇总对比
            summary_df = df[export_cols].copy()
            summary_df.columns = ['比例倍数', '易碎品数量', '总成本', '车辆总数', '平均体积利用率', '最高体积利用率', '单件成本']
            summary_df.to_excel(writer, sheet_name='汇总分析', index=False)
            
            # Sheet 2: 详细车辆装载清单 (合并所有比例的数据)
            all_details = []
            for _, row in df.iterrows():
                # 【修复】确保 _truck_details 存在且不为空
                if '_truck_details' in row and row['_truck_details']:
                    for truck in row['_truck_details']:
                        truck['比例倍数'] = row['Ratio']
                        all_details.append(truck)
            
            if all_details:
                detail_df = pd.DataFrame(all_details)
                # 重命名中文列
                detail_df = detail_df.rename(columns={
                    'truck_id': '车辆ID', 'type': '车型', 'vol_util': '体积利用率', 
                    'weight_util': '重量利用率', 'cost': '单车成本'
                })
                detail_df.to_excel(writer, sheet_name='车辆装载明细', index=False)

        # --- 绘图 A: 成本敏感性曲线 ---
        plt.figure(figsize=(8, 5))
        plt.plot(df['Ratio'], df['Total_Cost'], 'o-', color='#d62728', linewidth=2, markersize=8)
        plt.xlabel('易碎品比例倍数')
        plt.ylabel('总运输成本')
        plt.title('图A：成本敏感性曲线')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.xticks(ratios)
        # 【优化】添加数值标签
        for x_val, y_val in zip(df['Ratio'], df['Total_Cost']):
            plt.text(x_val, y_val + 50, f'{y_val:.0f}', ha='center', va='bottom', fontsize=9)
        plt.savefig(rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\FigA_Cost_{timestamp}.png")

        # --- 绘图 B: 资源利用效率对比（自适应纵轴）---
        x = np.arange(len(ratios))
        width = 0.35
        fig, ax = plt.subplots(figsize=(8, 5))
        
        vol_data = df['Avg_Vol_Util'] * 100
        weight_data = df['Avg_Weight_Util'] * 100
        
        rects1 = ax.bar(x - width/2, vol_data, width, label='体积利用率', color='#1f77b4')
        rects2 = ax.bar(x + width/2, weight_data, width, label='重量利用率', color='#ff7f0e')
        
        ax.set_ylabel('利用率 (%)')
        ax.set_title('图B：资源利用效率对比')
        ax.set_xticks(x)
        ax.set_xticklabels([str(r) + 'x' for r in ratios])
        ax.legend()
        ax.grid(axis='y', linestyle='--', alpha=0.6)
        
        # 【关键优化】自适应纵轴范围：如果数据差异小于5%，则截断纵轴以突出差异
        all_vals = np.concatenate([vol_data.values, weight_data.values])
        val_min, val_max = all_vals.min(), all_vals.max()
        val_range = val_max - val_min
        
        if val_range < 5:  # 差异小于5%时，启用截断纵轴
            bottom_limit = max(0, val_min - 1)
            top_limit = val_max + 2
            ax.set_ylim(bottom_limit, top_limit)
            # 添加截断标记
            ax.axhline(y=bottom_limit, color='red', linestyle=':', linewidth=1, alpha=0.5)
            ax.text(0, bottom_limit - 0.3, '纵轴已截断以突出差异', fontsize=8, color='red')
        
        # 添加数值标签
        for rect in rects1:
            height = rect.get_height()
            ax.text(rect.get_x() + rect.get_width()/2., height + 0.2,
                   f'{height:.1f}%', ha='center', va='bottom', fontsize=8)
        for rect in rects2:
            height = rect.get_height()
            ax.text(rect.get_x() + rect.get_width()/2., height + 0.2,
                   f'{height:.1f}%', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\FigB_Util_{timestamp}.png")

        # --- 绘图 C: 收敛趋势叠加（修复坐标对齐问题）---
        plt.figure(figsize=(10, 6))
        colors = ['#2ca02c', '#9467bd', '#17becf', '#e377c2', '#7f7f7f']
        
        # 【修复 3】图例使用 GA 实际收敛值，确保与曲线终点一致
        labels = []
        for i, r in enumerate(ratios):
            row = df.iloc[i]
            final_val = row['History_F'][-1] if row['History_F'] else 0
            labels.append(f"{r}x (收敛值: {final_val:.0f})")
        
        max_gen = 0
        for i, row in df.iterrows():
            if 'History_F' in row and len(row['History_F']) > 0:
                history_data = row['History_F']
                
                # 【修复 4】跳过初始种群 (第0代)，只画 1-20 代
                if len(history_data) > 20:
                    history_data = history_data[1:] 
                
                generations = range(1, len(history_data) + 1)
                plt.plot(generations, history_data, label=labels[i], color=colors[i], linewidth=2, marker='o', markersize=4)
                max_gen = max(max_gen, len(history_data))
        
        plt.xlabel('进化代数', fontsize=12)
        plt.ylabel('最优目标值 (运输成本)', fontsize=12)
        plt.title('图 C：收敛趋势对比（GA 评估值）', fontsize=13)
        plt.legend(title="易碎品比例", loc='upper right', fontsize=9)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.xlim(1, max_gen)
        
        # 【关键修复】确保纵轴从合理的最小值开始，避免视觉压缩
        all_history_vals = []
        for row in df.itertuples():
            if hasattr(row, 'History_F') and len(row.History_F) > 0:
                # 同样只取后 20 个值进行统计
                vals = row.History_F[1:] if len(row.History_F) > 20 else row.History_F
                all_history_vals.extend(vals)
        
        if all_history_vals:
            h_min, h_max = min(all_history_vals), max(all_history_vals)
            margin = (h_max - h_min) * 0.05
            plt.ylim(h_min - margin, h_max + margin)
        
        plt.tight_layout()
        plt.savefig(rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\FigC_Conv_{timestamp}.png", dpi=150)

        # --- 绘图 D: 资源利用效率对比（固定纵轴）---
        plt.figure(figsize=(8, 5))
        plt.plot(df['Ratio'], df['Avg_Vol_Util'] * 100, 'o-', color='#1f77b4', linewidth=2, markersize=8, label='体积利用率')
        plt.plot(df['Ratio'], df['Avg_Weight_Util'] * 100, 'o-', color='#ff7f0e', linewidth=2, markersize=8, label='重量利用率')
        plt.xlabel('易碎品比例倍数')
        plt.ylabel('利用率 (%)')
        plt.title('图D：资源利用效率对比')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.xticks(ratios)
        plt.ylim(0, 100)
        plt.legend()
        plt.savefig(rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\FigD_Util_{timestamp}.png")

        # --- 绘图 E: 成本敏感性曲线（对数坐标）---
        plt.figure(figsize=(8, 5))
        plt.plot(df['Ratio'], df['Total_Cost'], 'o-', color='#d62728', linewidth=2, markersize=8)
        plt.xlabel('易碎品比例倍数')
        plt.ylabel('总运输成本')
        plt.title('图E：成本敏感性曲线 (对数坐标)')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.xticks(ratios)
        plt.yscale('log')
        plt.savefig(rf"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result\FigE_Cost_Log_{timestamp}.png")
        
        plt.show()

        # 【关键修复】在所有图表绘制完成后，再清理内存中的大对象
        if '_truck_details' in df.columns:
            df.drop(columns=['_truck_details', 'History_F'], inplace=True)
        
        print(f">>> 灵敏度分析全部完成！图表与数据已保存至 result 文件夹。")
