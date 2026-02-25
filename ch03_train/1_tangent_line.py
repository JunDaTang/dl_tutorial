import numpy as np
import matplotlib.pyplot as plt
from common.gradient import numerical_diff

# 原函数
def f(x):
    return 0.01 * x ** 2 + 0.1 * x

# 得到切线方程：y = ax + b
def tangent_line(f, x0):
    # 1. 计算斜率：利用数值微分，计算当前点处的导数值
    a = numerical_diff(f, x0)
    print("切线斜率为：", a)
    # 2. 计算截距
    b = f(x0) - a * x0
    # 返回lambda表达式
    return lambda x: a * x + b

# 定义数据
x0 = 5.0

# 得到切线方程
tf = tangent_line(f, x0)

# 画图
x = np.arange(0.0, 20.0, 0.1)
y1 = f(x)
y2 = tf(x)

plt.plot(x, y1) # 画原函数曲线
plt.plot(x, y2) # 画切线

plt.xlabel("x")    # 坐标轴标签
plt.ylabel("y")
plt.show()