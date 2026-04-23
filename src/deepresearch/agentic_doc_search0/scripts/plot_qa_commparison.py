import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 数据
chunk_sizes = [200, 400, 600, 800, 1000, 1500, 2000]
scores = [0.81, 0.87, 0.19, 0.20, 0.10, 0.09, 0.04]

# 特殊系统数据
special_systems = ['Agentic', 'Segment v0.2']
special_scores = [0.79, 0.61]

# 创建图表
fig, ax = plt.subplots(figsize=(12, 6))

# 绘制柱状图
bars = ax.bar(range(len(chunk_sizes)), scores, color='steelblue', alpha=0.7, 
              label='Chunk Size Performance')

# 在柱状图上添加数值标签
for i, (bar, score) in enumerate(zip(bars, scores)):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{score:.2f}',
            ha='center', va='bottom', fontsize=9)

# 添加特殊系统的水平线和标记
colors = ['red', 'orange']
markers = ['o', 's']

for i, (system, score, color, marker) in enumerate(zip(special_systems, special_scores, colors, markers)):
    # 绘制水平虚线
    ax.axhline(y=score, color=color, linestyle='--', linewidth=2, alpha=0.7)
    
    # 在右侧添加标记点
    ax.plot(len(chunk_sizes)-0.5, score, marker=marker, markersize=10, 
            color=color, label=f'{system}: {score:.2f}', zorder=5)

# 设置x轴
ax.set_xticks(range(len(chunk_sizes)))
ax.set_xticklabels(chunk_sizes)
ax.set_xlabel('Chunk Size', fontsize=12, fontweight='bold')

# 设置y轴
ax.set_ylabel('RAG QA Answer Score', fontsize=12, fontweight='bold')
ax.set_ylim(0, 1.0)

# 添加网格
ax.grid(axis='y', alpha=0.3, linestyle='--')

# 添加标题
ax.set_title('RAG QA Performance: Chunk Size vs Special Systems', 
             fontsize=14, fontweight='bold', pad=20)

# 添加图例
ax.legend(loc='upper right', fontsize=10, framealpha=0.9)

# 优化布局
plt.tight_layout()

# 显示图表
plt.show()

# 如果需要保存图片
plt.savefig('rag_qa_performance.png', dpi=300, bbox_inches='tight')