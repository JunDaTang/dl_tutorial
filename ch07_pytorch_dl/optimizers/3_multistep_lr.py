import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.optim import SGD
from torch.optim.lr_scheduler import MultiStepLR     # 指定间隔衰减学习率策略

# 定义目标函数（损失函数），传入向量 X
def f(X):
    return 0.05 * X[0] ** 2 + X[1] ** 2

# 1. 初始化参数
X = torch.tensor([-7, 2], dtype=torch.float, requires_grad=True)

# 2. 定义超参数
lr = 0.9
num_iter = 500

# 3. 定义不同的优化器，进行训练

# 3.1 定义优化器和学习率衰减策略
optimizer = SGD([X], lr=lr)
lr_scheduler = MultiStepLR(optimizer, milestones=[10, 50, 200], gamma=0.7)

# 3.2 梯度下降法训练

# 定义列表，保存下降轨迹及学习率变化轨迹
x1_list = []
x2_list = []
lr_list = []

# 循环迭代
for i in range(num_iter):
    x1_list.append(X[0].detach().numpy().copy())
    x2_list.append(X[1].detach().numpy().copy())
    lr_list.append(optimizer.param_groups[0]['lr'])

    # 1. 前向传播，直接计算出损失值
    y = f(X)
    # 2. 反向传播，计算梯度
    y.backward()
    # 3. 更新参数
    optimizer.step()
    # 4. 梯度清零
    optimizer.zero_grad()
    # 5. 更新学习率
    lr_scheduler.step()

plt.rcParams['font.sans-serif'] = ['KaiTi']
plt.rcParams['axes.unicode_minus'] = False

# 划分子图
fig, ax = plt.subplots(1, 2, figsize=(12, 4))

# 绘制等高线图和下降过程
x1_grid, x2_grid = np.meshgrid( np.linspace(-7, 7, 100), np.linspace(-2, 2, 100) )
y_grid = 0.05 * x1_grid ** 2 + x2_grid ** 2
ax[0].contour(x1_grid, x2_grid, y_grid, colors='gray', levels=30)
ax[0].set_title('梯度下降过程')
ax[0].plot(x1_list, x2_list, color='red')

# 绘制学习率衰减曲线
ax[1].plot(lr_list, color="k")
ax[1].set_title("学习率衰减")

plt.show()

