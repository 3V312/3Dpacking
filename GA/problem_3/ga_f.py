import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
import copy
import gc
from Pack_ExtremPoint import config as pkg_config
from GA.tools.Fitness import PackingProblem, ValidItemSampling
from GA.tools.Draw import draw_utilization_comparison, draw_multi_convergence
from GA.tools.resources import (
    create_ga_algorithm,
    run_ga_with_pool,
    calc_truck_statistics,
    extract_history_f_values,
    plot_and_save,
    save_sensitivity_excel
)

def run_sensitivity_task(mode="min_cost", n_jobs=8, n_gen=15, g3_ratio=1.0):
    original_count = 300
    new_g3_count = int(original_count * g3_ratio)
    diff = new_g3_count - original_count
    original_config = copy.deepcopy(pkg_config.ITEMS_CONFIG)
    
    try:
        pkg_config.ITEMS_CONFIG["G3"]["count"] = new_g3_count
        other_categories = ["G1", "G2", "G4", "G5"]
        original_other_total = sum(pkg_config.ITEMS_CONFIG[cat]["count"] for cat in other_categories)
        
        for cat in other_categories:
            original_cat_count = original_config[cat]["count"]
            ratio = original_cat_count / original_other_total
            adjustment = int(diff * ratio)
            new_count = original_cat_count - adjustment
            pkg_config.ITEMS_CONFIG[cat]["count"] = max(0, new_count)
        
        adjusted_info = ", ".join([f"{cat}: {pkg_config.ITEMS_CONFIG[cat]['count']}" for cat in other_categories])
        print(f">>> [灵敏度分析] 易碎品比例: {g3_ratio}x | G3: {new_g3_count} | {adjusted_info}")

        problem = PackingProblem(mode=mode, fixed_model=None)
        
        algorithm = create_ga_algorithm(
            pop_size=100,
            sampling=ValidItemSampling(),
            n_items=50,
            n_trucks=10,
            item_range=(1, 6),
            truck_range=(1, 3)
        )
        
        res = run_ga_with_pool(problem, algorithm, n_gen=n_gen, n_jobs=n_jobs,
                              seed=1, save_history=True, verbose=False)
        
        if res.X is None:
            return {}
        
        detailed_result = problem.get_detailed_result(res.X)
        stats = calc_truck_statistics(detailed_result.get("history", []))
        
        total_items = sum(pkg_config.ITEMS_CONFIG[g]['count'] for g in pkg_config.ITEMS_CONFIG)
        history_f_values = extract_history_f_values(res.history)
        ga_best_cost = history_f_values[-1] if history_f_values else 0.0
        
        return {
            "Ratio": float(g3_ratio),
            "G3_Count": int(new_g3_count),
            "Total_Cost": float(ga_best_cost),
            "Real_Trucks": int(detailed_result.get("total_trucks", 0)),
            "Avg_Vol_Util": stats['avg_vol_util'],
            "Max_Vol_Util": stats['max_vol_util'],
            "Min_Vol_Util": stats['min_vol_util'],
            "Avg_Weight_Util": stats['avg_weight_util'],
            "Cost_Per_Item": float(ga_best_cost / total_items) if total_items > 0 else 0.0,
            "History_F": history_f_values,
            "_truck_details": stats['truck_details']
        }
    
    except Exception as e:
        print(f"!!! 运行出错 (Ratio {g3_ratio}): {str(e)}")
        return {}
    
    finally:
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

    if not results_summary:
        print("\n未获得有效数据！")
    else:
        df = pd.DataFrame(results_summary)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        output_dir = r"D:\PyCharm 2025.2.3\PROJECTS\3Dpacking\result"
        
        export_cols = ['Ratio', 'G3_Count', 'Total_Cost', 'Real_Trucks', 
                      'Avg_Vol_Util', 'Max_Vol_Util', 'Cost_Per_Item']
        
        csv_path, excel_path = save_sensitivity_excel(
            df=df,
            export_cols=export_cols,
            timestamp=timestamp,
            output_dir=output_dir,
            sheet_name='汇总分析',
            detail_data=True
        )
        
        plot_and_save(
            x=df['Ratio'].values,
            y=df['Total_Cost'].values,
            xlabel='易碎品比例倍数',
            ylabel='总运输成本',
            title='图A：成本敏感性曲线',
            save_path=f"{output_dir}\\FigA_Cost_{timestamp}.png",
            color='#E63946',
            xticks=ratios
        )
        
        vol_data = df['Avg_Vol_Util'].values * 100
        weight_data = df['Avg_Weight_Util'].values * 100
        
        draw_utilization_comparison(
            x=ratios,
            vol_data=vol_data,
            weight_data=weight_data,
            ratios=ratios,
            title='图B：资源利用效率对比',
            save_path=f"{output_dir}\\FigB_Util_{timestamp}.png"
        )
        
        colors = ['#E63946', '#F1FAEE', '#A8DADC', '#457B9D', '#1D3557']
        draw_multi_convergence(
            df_history=df,
            ratios=ratios,
            colors=colors,
            xlabel='进化代数',
            ylabel='最优目标值 (运输成本)',
            title='图 C：收敛趋势对比（GA 评估值）',
            save_path=f"{output_dir}\\FigC_Conv_{timestamp}.png"
        )
        
        plt.figure(figsize=(8, 5))
        plt.plot(df['Ratio'].values, df['Avg_Vol_Util'].values * 100, 
                'o-', color='#2A9D8F', label='体积利用率')
        plt.plot(df['Ratio'].values, df['Avg_Weight_Util'].values * 100, 
                'o-', color='#E9C46A', label='重量利用率')
        plt.xlabel('易碎品比例倍数')
        plt.ylabel('利用率 (%)')
        plt.title('图D：资源利用效率对比')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.xticks(ratios)
        plt.ylim(0, 100)
        plt.legend()
        plt.tight_layout()
        save_path_d = f"{output_dir}\\FigD_Util_{timestamp}.png"
        plt.savefig(save_path_d, dpi=150, bbox_inches='tight')
        print(f"✓ 图表已保存: {save_path_d}")
        
        plot_and_save(
            x=df['Ratio'].values,
            y=df['Total_Cost'].values,
            xlabel='易碎品比例倍数',
            ylabel='总运输成本',
            title='图E：成本敏感性曲线 (对数坐标)',
            save_path=f"{output_dir}\\FigE_Cost_Log_{timestamp}.png",
            color='#F4A261',
            xticks=ratios,
            log_scale=True
        )
        
        plt.show()
        
        if '_truck_details' in df.columns:
            df.drop(columns=['_truck_details', 'History_F'], inplace=True)
        
        print(f"\n>>> 灵敏度分析全部完成！")
        print(f"✓ CSV 数据: {csv_path}")
        print(f"✓ Excel 报告: {excel_path}")
        print(f"✓ 所有图表已保存至 result 文件夹")

