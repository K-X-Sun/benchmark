import json
import os
from collections import defaultdict

def calculate_hit_rates(relevant_pdf, qas):
    """
    计算两种统计方法下的Top5和Top10命中率
    """
    # 统计结果
    stats_method1 = {
        'top5_hits': 0,
        'top10_hits': 0,
        'total_cases': 0,
        'total_relevant_pdfs': 0
    }

    stats_method2 = {
        'top5_hits': 0,
        'top10_hits': 0,
        'total_cases': 0,
        'total_relevant_pdfs': 0
    }

    detailed_results = []

    for i, qa in enumerate(qas):
        if i >= len(relevant_pdf):
            print(f"Warning: No prediction for case {i}")
            continue

        # 真实相关的PDF
        true_pdfs = qa["pdf_paths"]
        # 预测的PDF列表
        pred_pdfs = relevant_pdf[i]

        # 获取真实PDF所在的文件夹
        true_folder = os.path.dirname(true_pdfs[0])

        # 方法1：直接计算命中率
        method1_top5_hits, method1_top10_hits = calculate_hits(true_pdfs, pred_pdfs)

        # 方法2：排除同文件夹的预测PDF后计算命中率
        filtered_pred_pdfs = []
        for pred_pdf in pred_pdfs:
            pred_folder = os.path.dirname(pred_pdf)
            # 如果预测PDF不在真实PDF的文件夹中，或者它本身就是真实PDF之一，则保留
            if pred_folder != true_folder or pred_pdf in true_pdfs:
                filtered_pred_pdfs.append(pred_pdf)

        method2_top5_hits, method2_top10_hits = calculate_hits(true_pdfs, filtered_pred_pdfs)

        # 更新统计
        stats_method1['total_cases'] += 1
        stats_method1['total_relevant_pdfs'] += len(true_pdfs)
        stats_method1['top5_hits'] += method1_top5_hits
        stats_method1['top10_hits'] += method1_top10_hits

        stats_method2['total_cases'] += 1
        stats_method2['total_relevant_pdfs'] += len(true_pdfs)
        stats_method2['top5_hits'] += method2_top5_hits
        stats_method2['top10_hits'] += method2_top10_hits

        # 记录详细结果
        case_result = {
            'case_id': i,
            'true_pdfs': true_pdfs,
            'pred_pdfs': pred_pdfs,
            'filtered_pred_pdfs': filtered_pred_pdfs,
            'method1_top5_hits': method1_top5_hits,
            'method1_top10_hits': method1_top10_hits,
            'method2_top5_hits': method2_top5_hits,
            'method2_top10_hits': method2_top10_hits,
        }
        detailed_results.append(case_result)

    return stats_method1, stats_method2, detailed_results

def calculate_hits(true_pdfs, pred_pdfs):
    """
    计算在预测列表中的命中数量
    """
    top5_hits = 0
    top10_hits = 0

    # 检查Top5
    top5_pred = pred_pdfs[:5] if len(pred_pdfs) >= 5 else pred_pdfs
    for true_pdf in true_pdfs:
        if true_pdf in top5_pred:
            top5_hits += 1

    # 检查Top10
    top10_pred = pred_pdfs[:10] if len(pred_pdfs) >= 10 else pred_pdfs
    for true_pdf in true_pdfs:
        if true_pdf in top10_pred:
            top10_hits += 1

    return top5_hits, top10_hits

def print_results(stats_method1, stats_method2):
    """
    打印统计结果
    """
    print("=" * 60)
    print("命中率统计结果")
    print("=" * 60)

    print("\n方法1：直接计算命中率")
    print("-" * 30)
    method1_top5_rate = stats_method1['top5_hits'] / stats_method1['total_relevant_pdfs'] * 100
    method1_top10_rate = stats_method1['top10_hits'] / stats_method1['total_relevant_pdfs'] * 100

    print(f"Top5命中率: {method1_top5_rate:.2f}% ({stats_method1['top5_hits']}/{stats_method1['total_relevant_pdfs']})")
    print(f"Top10命中率: {method1_top10_rate:.2f}% ({stats_method1['top10_hits']}/{stats_method1['total_relevant_pdfs']})")
    print(f"总案例数: {stats_method1['total_cases']}")
    print(f"总相关PDF数: {stats_method1['total_relevant_pdfs']}")

    print("\n方法2：排除同文件夹预测后计算命中率")
    print("-" * 30)
    method2_top5_rate = stats_method2['top5_hits'] / stats_method2['total_relevant_pdfs'] * 100
    method2_top10_rate = stats_method2['top10_hits'] / stats_method2['total_relevant_pdfs'] * 100

    print(f"Top5命中率: {method2_top5_rate:.2f}% ({stats_method2['top5_hits']}/{stats_method2['total_relevant_pdfs']})")
    print(f"Top10命中率: {method2_top10_rate:.2f}% ({stats_method2['top10_hits']}/{stats_method2['total_relevant_pdfs']})")
    print(f"总案例数: {stats_method2['total_cases']}")
    print(f"总相关PDF数: {stats_method2['total_relevant_pdfs']}")

    # print("\n=" * 60)

def save_detailed_results(detailed_results, filename="detailed_results.json"):
    """
    保存详细结果到文件
    """
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(detailed_results, f, indent=2, ensure_ascii=False)
    print(f"\n详细结果已保存到: {filename}")

# 主程序
if __name__ == "__main__":
    # 加载数据
    with open(r"D:\Code\DeepResearch\src\deepresearch\inference\relevant_pdf_claude.json", "r", encoding='utf-8') as f:
        relevant_pdf = json.load(f)

    with open(r"D:\Code\paper_search\questions_answers_v2.json", "r", encoding='utf-8') as f:
        qas = json.load(f)

    print(f"加载了 {len(qas)} 个真实案例")
    print(f"加载了 {len(relevant_pdf)} 个预测结果")

    # 计算命中率
    stats_method1, stats_method2, detailed_results = calculate_hit_rates(relevant_pdf, qas)

    # 打印结果
    print_results(stats_method1, stats_method2)

    # 保存详细结果（可选）
    save_detailed_results(detailed_results)

    print(','.join([str(x['method1_top5_hits']) for x in detailed_results]))
    # 显示几个具体案例作为示例
    # print("\n前3个案例的详细信息:")
    # print("-" * 60)
    # for i, result in enumerate(detailed_results[:3]):
    #     print(f"\n案例 {result['case_id']}:")
    #     print(f"  真实PDF数量: {len(result['true_pdfs'])}")
    #     print(f"  预测PDF数量: {len(result['pred_pdfs'])}")
    #     print(f"  过滤后PDF数量: {len(result['filtered_pred_pdfs'])}")
    #     print(f"  方法1 - Top5命中: {result['method1_top5_hits']}, Top10命中: {result['method1_top10_hits']}")
    #     print(f"  方法2 - Top5命中: {result['method2_top5_hits']}, Top10命中: {result['method2_top10_hits']}")