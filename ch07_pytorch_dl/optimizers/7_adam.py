import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.optim import SGD, Adam, AdamW     # 随机梯度下降法，Adam

# 定义目标函数（损失函数），传入向量 X
def f(X):
    return 0.05 * X[0] ** 2 + X[1] ** 2

# 梯度下降法函数，将数据和优化器、迭代次数传入
def gradient_descent(X, optimizer, num_iter):
    # 定义列表，保存下降轨迹
    x1_list = []
    x2_list = []

    # 循环迭代
    for i in range(num_iter):
        x1_list.append(X[0].detach().numpy().copy())
        x2_list.append(X[1].detach().numpy().copy())

        # 1. 前向传播，直接计算出损失值
        y = f(X)
        # 2. 反向传播，计算梯度
        y.backward()
        # 3. 更新参数
        optimizer.step()
        # 4. 梯度清零
        optimizer.zero_grad()

    return x1_list, x2_list

# 测试主流程

# 1. 初始化参数
X = torch.tensor([-7, 2], dtype=torch.float, requires_grad=True)

# 2. 定义超参数
lr = 0.1
num_iter = 500

# 3. 定义不同的优化器，进行训练

# 3.1 SGD
# 复制一份X，单独操作
X_clone = X.clone().detach().requires_grad_(True)

optimizer = SGD([X_clone], lr=lr)

# 调用梯度下降法训练
x1_list, x2_list = gradient_descent(X_clone, optimizer, num_iter)
plt.plot(x1_list, x2_list, color='red')

# 3.2 Adam
X_clone = X.clone().detach().requires_grad_(True)
optimizer = Adam([X_clone], lr=lr, betas=(0.9, 0.999))
# 调用梯度下降法训练
x1_list, x2_list = gradient_descent(X_clone, optimizer, num_iter)
plt.plot(x1_list, x2_list, color='blue')

# 绘制等高线图
x1_grid, x2_grid = np.meshgrid( np.linspace(-7, 7, 100), np.linspace(-2, 2, 100) )
y_grid = 0.05 * x1_grid ** 2 + x2_grid ** 2
plt.contour(x1_grid, x2_grid, y_grid, colors='gray', levels=30)
plt.legend(["SGD", "Adam"])
plt.show()