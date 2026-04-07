import numpy as np
import matplotlib.pyplot as plt

# Data
x_labels = ['$10^{-3}$', '$10^{-2}$', '$2×10^{-2}$', '$10^{-1}$', '$2×10^{-1}$']
y = np.array([
    [0.9925, 0.9900, 0.9925, 0.9850, 0.987],  # Handwritten
    [0.9380, 0.9057, 0.8973, 0.7107, 0.6688], # Caltech101-20
    # [0.6128, 0.5329, 0.5095, 0.3411, 0.3251], # Scene15
    [0.7754, 0.7568, 0.7543, 0.7450, 0.7414], # CiteSeer
    [0.3460, 0.3314, 0.3321, 0.3425, 0.3510], # NUSWIDE-OBJ
    [0.7928, 0.7712, 0.7625, 0.7677, 0.7625]  # Reuters1200
])
curve_names = ["Handwritten", "Caltech101-20", "CiteSeer", "NUSWIDE-OBJ", "Reuters1200"]

# Plot Settings
plt.figure(figsize=(10, 8))
plt.rcParams.update({
    'font.size': 24,          # 基础字体大小
    'axes.labelsize': 26,     # 轴标签字体大小
    'axes.titlesize': 26,     # 标题字体大小
    'xtick.labelsize': 24,    # x轴刻度标签大小
    'ytick.labelsize': 24,    # y轴刻度标签大小
    'legend.fontsize': 20,    # 图例字体大小
})

# Plotting all curves in one figure
colors = ['darkgreen', 'blue', 'orange', 'red', 'purple', 'brown']  # 每条曲线的颜色
markers = ['o', 's', 'd', '^', 'v', 'p']  # 每条曲线的标记形状

for i in range(y.shape[0]):
    plt.plot(range(len(x_labels)), y[i], 
             marker=markers[i], markerfacecolor='white', markeredgecolor=colors[i], 
             linestyle='-', color=colors[i], linewidth=5, markersize=10, 
             label=curve_names[i])

# Adding labels and legend
plt.xlabel('Increasing Rate of $\lambda$')  # x轴标签
plt.ylabel('Accuracy (ACC)')   # y轴标签
plt.xticks(range(len(x_labels)), x_labels)  # 设置x轴刻度
plt.ylim(0.2, 1)  # y轴范围
plt.legend(loc='lower right')  # 图例位置

# Display
plt.tight_layout()



# Save the plot as a PDF
plt.savefig('ps.pdf', format='pdf')
plt.show()
