import numpy as np
from common.functions import *
from common.gradient import numerical_gradient

class TwoLayerNet():
    # 初始化方法
    def __init__(self, input_size, hidden_size, output_size, weight_init_std=0.01):
        # 定义属性：保存参数的字典
        self.params = {}
        self.params['W1'] = np.random.randn(input_size, hidden_size) * weight_init_std
        self.params['b1'] = np.zeros(hidden_size)
        self.params['W2'] = np.random.randn(hidden_size, output_size) * weight_init_std
        self.params['b2'] = np.zeros(output_size)
    # 前向传播（预测）
    def forward(self, X):
        W1, W2 = self.params['W1'], self.params['W2']
        b1, b2 = self.params['b1'], self.params['b2']
        # 逐层传递
        a1 = X @ W1 + b1
        z1 = sigmoid(a1)
        a2 = z1 @ W2 + b2
        y = softmax(a2)
        return y

    # 计算损失
    def loss(self, x, t):
        y = self.forward(x)
        return cross_entropy_error(y, t)

    # 预测准确率
    def accuracy(self, x, t):
        # 前向传播，得到预测概率
        y_proba = self.forward(x)
        # 根据预测概率，得到预测分类标签
        y_pred = np.argmax(y_proba, axis=1)
        # 与真实分类标签对比，统计准确个数
        acc = np.sum(y_pred == t) / x.shape[0]
        return acc

    # 计算梯度
    def numerical_gradient(self, x, t):
        # 构造目标函数（损失函数）
        loss_f = lambda _: self.loss(x, t)
        # 对每个参数计算梯度，保存在字典里
        grads = {}
        grads['W1'] = numerical_gradient(loss_f, self.params['W1'])
        grads['b1'] = numerical_gradient(loss_f, self.params['b1'])
        grads['W2'] = numerical_gradient(loss_f, self.params['W2'])
        grads['b2'] = numerical_gradient(loss_f, self.params['b2'])
        return grads