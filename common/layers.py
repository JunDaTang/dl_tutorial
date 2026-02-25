# ReLU
class Relu:
    # 初始化
    def __init__(self):
        self.mask = None
    # 前向传播，输入数据x，输出y
    def forward(self, x):
        self.mask = (x <= 0)
        y = x.copy()
        y[self.mask] = 0
        return y
    # 反向传播，输入后面层传来的局部导数dy，输出dx
    def backward(self, dy):
        dx = dy.copy()
        dx[self.mask] = 0
        return dx

from common.functions import *

# Sigmoid
class Sigmoid:
    # 初始化
    def __init__(self):
        self.y = None

    # 前向传播
    def forward(self, x):
        y = sigmoid(x)
        self.y = y
        return y

    # 反向传播
    def backward(self, dy):
        dx = dy * self.y * (1.0 - self.y)
        return dx

# 全连接层
class Affine:
    # 初始化
    def __init__(self, W, b):
        self.W = W
        self.b = b
        # 将输入X保存为属性，方便反向传播计算
        self.X = None
        # 保存原始X的形状（考虑高维张量的场景）
        self.original_x_shape = None
        # 保存本层参数的梯度
        self.dW = None
        self.db = None


    # 前向传播
    def forward(self, X):
        self.original_x_shape = X.shape
        self.X = X.reshape(X.shape[0], -1)
        Y = self.X @ self.W + self.b
        return Y

    # 反向传播
    def backward(self, dY):
        dX = dY @ self.W.T
        self.dW = self.X.T @ dY
        self.db = np.sum(dY, axis=0)

        dX = dX.reshape(*self.original_x_shape)
        return dX

# 带损失的输出层
class SoftmaxWithLoss:
    # 初始化
    def __init__(self):
        self.loss = None
        self.y = None
        self.t = None

    # 前向传播
    def forward(self, x, t):
        self.t = t
        self.y = softmax(x)
        self.loss = cross_entropy_error(self.y, self.t)
        return self.loss

    # 反向传播
    def backward(self, dy=1):
        n = self.t.shape[0]
        # 分情况讨论：如果t是独热编码标签，直接代入公式
        if self.t.size == self.y.size:
            dx = self.y - self.t
        # 如果t是顺序编码标签
        else:
            dx = self.y.copy()
            dx[ np.arange(n), self.t ] -= 1

        return dx * dy / n
