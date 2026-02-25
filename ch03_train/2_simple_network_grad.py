import numpy as np
from common.functions import *
from common.gradient import numerical_gradient

# 定义一个单层简单网络类
class SimpleNet:
    # 初始化
    def __init__(self):
        self.W = np.random.randn(2, 3)
        self.b = np.zeros(3)
    # 前向传播：由x预测y
    def forward(self, X):
        a = X @ self.W + self.b
        y = softmax(a)
        return y
    # 计算损失
    def loss(self, x, t):
        y = self.forward(x)
        loss_value = cross_entropy_error(y, t)
        return loss_value


if __name__ == '__main__':
    # 1。准备数据
    x = np.array([0.6, 0.9])
    t = np.array([0, 0, 1])
    # 2. 创建模型
    net = SimpleNet()
    # 3. 计算参数W的梯度
    # 另外自定义一个损失函数，是参数的函数
    loss_f = lambda _: net.loss(x, t)
    gradW = numerical_gradient(loss_f, net.W)

    print("W 的梯度为：\n", gradW)