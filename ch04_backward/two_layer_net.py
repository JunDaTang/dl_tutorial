from collections import OrderedDict

import numpy as np
from common.functions import *
from common.gradient import numerical_gradient
from common.layers import *

class TwoLayerNet():
    # 初始化方法
    def __init__(self, input_size, hidden_size, output_size, weight_init_std=0.01):
        # 定义属性：保存参数的字典
        self.params = {}
        self.params['W1'] = np.random.randn(input_size, hidden_size) * weight_init_std
        self.params['b1'] = np.zeros(hidden_size)
        self.params['W2'] = np.random.randn(hidden_size, output_size) * weight_init_std
        self.params['b2'] = np.zeros(output_size)

        # 构建神经网络中的层
        self.layers = OrderedDict()
        self.layers['Affine1'] = Affine(self.params['W1'], self.params['b1'])
        self.layers['ReLU1'] = Relu()
        self.layers['Affine2'] = Affine(self.params['W2'], self.params['b2'])
        self.lastLayer = SoftmaxWithLoss()

    # 前向传播（预测）
    def forward(self, x):
        for layer in self.layers.values():
            x = layer.forward(x)
        return x

    # 计算损失
    def loss(self, x, t):
        y = self.forward(x)
        return self.lastLayer.forward(y, t)

    # 预测准确率
    def accuracy(self, x, t):
        # 前向传播，得到预测输出
        y = self.forward(x)
        # 根据预测概率，得到预测分类标签
        y_pred = np.argmax(y, axis=1)
        # 与真实分类标签对比，统计准确个数
        acc = np.sum(y_pred == t) / x.shape[0]
        return acc

    # 数值微分方法计算梯度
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
    # 反向传播法计算梯度
    def gradient(self, x, t):
        # 前向传播，直到计算出损失，保存计算梯度所需要的数据
        self.loss(x, t)
        # 反向传播，计算梯度
        layers = list(self.layers.values())
        layers.reverse()
        dy = self.lastLayer.backward()
        for layer in layers:
            dy = layer.backward(dy)
        # 提取各全连接层的参数梯度，返回
        grads = {}
        grads['W1'], grads['b1'] = self.layers['Affine1'].dW, self.layers['Affine1'].db
        grads['W2'], grads['b2'] = self.layers['Affine2'].dW, self.layers['Affine2'].db
        return grads