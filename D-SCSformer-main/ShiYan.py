import matplotlib.pyplot as plt
import numpy as np

# 模拟数据（你可以根据实际数据替换）
# 储存时间（单位：天）
x = np.array([0, 50, 100, 150, 200, 250])

# 各品质等级的比例值
y_1 = np.array([1, 0.9, 0.8, 0.6, 0.4, 0.3])  # 优质花生（黄色）
y_2 = np.array([0, 0.1, 0.15, 0.2, 0.3, 0.4])  # 轻度氧化花生（橙色）
y_3 = np.array([0, 0, 0.05, 0.1, 0.2, 0.3])  # 中度氧化花生（灰色）
y_4 = np.array([0, 0, 0.05, 0.1, 0.2, 0.25])  # 重度氧化花生（粉色）
y_5 = np.array([0, 0, 0.05, 0.1, 0.15, 0.2])  # 极度劣变花生（绿色）

# 绘制堆叠柱状图
fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(x, y_1, color='#FFD700', label='优质花生', alpha=0.7)
ax.bar(x, y_2, bottom=y_1, color='#FF8C00', label='轻度氧化花生', alpha=0.7)
ax.bar(x, y_3, bottom=y_1 + y_2, color='#D3D3D3', label='中度氧化花生', alpha=0.7)
ax.bar(x, y_4, bottom=y_1 + y_2 + y_3, color='#FFB6C1', label='重度氧化花生', alpha=0.7)
ax.bar(x, y_5, bottom=y_1 + y_2 + y_3 + y_4, color='#98FB98', label='极度劣变花生', alpha=0.7)

# 设置图表标题和标签
ax.set_title('花生品质变化', fontsize=16, color='white')
ax.set_xlabel('贮藏时间', fontsize=12, color='white')
ax.set_ylabel('占比', fontsize=12, color='white')

# 设置背景色和坐标轴刻度颜色
ax.set_facecolor('black')
ax.tick_params(axis='both', labelcolor='white')

# 添加图例
ax.legend(title="品质等级", loc='upper right', fontsize=10, title_fontsize=12)

# 显示图形
plt.show()