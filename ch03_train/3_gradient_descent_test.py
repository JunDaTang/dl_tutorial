import numpy as np
import matplotlib.pyplot as plt
from common.gradient import gradient_descent    # 梯度下降

# 目标函数：f(x1, x2) = x1^2 + x2^2
def f(x):
    return x[0] ** 2 + x[1] ** 2

# 测试主流程
# 1. 定义初始点
init_x = np.array([-3.0, 4.0])

# 2. 定义超参数
lr = 0.1
num_iters = 20

# 3. 梯度下降法求最小值点
x, x_history = gradient_descent(f, init_x, lr, num_iters)

print("最小值点为：", x)
print("函数最小值：", f(x))
print(x_history)

# 画图
plt.scatter(x_history[:, 0], x_history[:, 1])

plt.plot([-5, 5], [0, 0], '--b')
plt.plot([0, 0], [-5, 5], '--b')

plt.xlabel("x1")
plt.ylabel("x2")

plt.show()