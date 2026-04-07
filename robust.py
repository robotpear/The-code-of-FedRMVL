import matplotlib.pyplot as plt
import numpy as np

# 数据
noise_levels = ['0.1', '1', '10']  # 高斯噪声参数
FedAvg = [0.9010,0.8500,0.2975]      # FedAvg的ACC
FedProx = [0.8905,0.8475,0.3000]     # FedProx的ACC
SCAFFOLD = [0.9100,0.8900,0.3475]    # SCAFFOLD的ACC
beta = [0.9153,0.8976,0.5313]
FedTMC = [0.9725,0.9675,0.8465]      # FedTMC的ACC

# 设置柱状图参数
x = np.arange(len(noise_levels))  # 横坐标位置
width = 0.2  # 柱状图宽度

# 设置字体和图形大小
plt.rcParams.update({
    'font.size': 24,          # 基础字体大小
    'axes.labelsize': 26,     # 轴标签字体大小
    'axes.titlesize': 26,     # 标题字体大小
    'xtick.labelsize': 24,    # x轴刻度标签大小
    'ytick.labelsize': 24,    # y轴刻度标签大小
    'legend.fontsize': 20,    # 图例字体大小
})

# 计算FedTMC与其他算法的差异
diff_FedAvg = [round(FedTMC[i] - FedAvg[i], 4) for i in range(len(FedTMC))]
diff_FedProx = [round(FedTMC[i] - FedProx[i], 4) for i in range(len(FedTMC))]
diff_beta = [round(FedTMC[i] - beta[i], 4) for i in range(len(beta))]
diff_SCAFFOLD = [round(FedTMC[i] - SCAFFOLD[i], 4) for i in range(len(FedTMC))]

# 绘制柱状图
plt.figure(figsize=(12, 8))
plt.bar(x - 1.5*width, FedAvg, width, label='FedAvg', color='darkblue', edgecolor='black')
plt.bar(x - 0.5*width, FedProx, width, label='FedProx', color='darkgreen', edgecolor='black')
plt.bar(x + 0.5*width, SCAFFOLD, width, label='SCAFFOLD', color='darkorange', edgecolor='black')
plt.bar(x + 1.5*width, beta, width, label= r'$\beta$-predBayes', color='purple', edgecolor='black')
plt.bar(x + 2.5*width, FedTMC, width, label='FedTMC', color='darkred', edgecolor='black')

# 标注FedTMC与其他算法的差异
for i in range(len(noise_levels)):
    # FedAvg差异
    plt.text(x[i] - 1.5*width, FedAvg[i] + 0.02, f'+{diff_FedAvg[i]:.2f}', 
             ha='center', va='bottom', fontsize=16, color='darkblue')
    # FedProx差异
    plt.text(x[i] - 0.5*width, FedProx[i] + 0.02, f'+{diff_FedProx[i]:.2f}', 
             ha='center', va='bottom', fontsize=16, color='darkgreen')
    # SCAFFOLD差异
    plt.text(x[i] + 0.5*width, SCAFFOLD[i] + 0.02, f'+{diff_SCAFFOLD[i]:.2f}', 
             ha='center', va='bottom', fontsize=16, color='darkorange')
    plt.text(x[i] + 1.5*width, beta[i] + 0.02, f'+{diff_beta[i]:.2f}', 
             ha='center', va='bottom', fontsize=16, color='purple')

# 添加标签和图例
plt.xlabel('Gaussian Noise Parameter $\sigma$')
plt.ylabel('Accuracy (ACC)')
plt.xticks(x, noise_levels)  # 设置x轴刻度标签
plt.ylim(0, 1)  # y轴范围
plt.legend(loc='upper right')

# 添加网格线
plt.grid(axis='y', linestyle='--', alpha=0.6)

# 保存图像并显示
plt.tight_layout()
plt.savefig('hwrobust.pdf', format='pdf')  # 保存为PDF文件
plt.show()
