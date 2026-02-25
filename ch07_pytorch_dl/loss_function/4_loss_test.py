import torch
from torch import nn, optim

# 定义单层神经网络类
class Model(nn.Module):
    # 初始化
    def __init__(self):
        super().__init__()
        # 定义全连接层
        self.linear1 = nn.Linear(5, 3)
        # 初始化参数
        self.linear1.weight.data = torch.tensor(
            [
                [0.1, 0.2, 0.3],
                [0.4, 0.5, 0.6],
                [0.7, 0.8, 0.9],
                [1.0, 1.1, 1.2],
                [1.3, 1.4, 1.5],
            ]
        ).T
        self.linear1.bias.data = torch.tensor([1.0, 2.0, 3.0])

    # 前向传播
    def forward(self, x):
        y = self.linear1(x)
        return y

# 测试主流程
# 1. 准备数据
# 输入数据，2×5
X = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=torch.float)
# 目标值，2×3
target = torch.tensor([[0, 0, 0], [0, 0, 0]], dtype=torch.float)

# 2. 创建模型
model = Model()

# 3. 前向传播，计算预测输出值
y_pred = model(X)
print(y_pred)

# 4. 计算损失
loss = nn.MSELoss()
loss_value = loss(y_pred, target)
print(loss_value)

# 5. 反向传播，计算梯度
loss_value.backward()
print(model.linear1.weight.grad)
print(model.linear1.bias.grad)

# 6. 执行一步梯度下降，更新参数
# 定义优化器
optimizer = optim.SGD(model.parameters(), lr=0.01)
optimizer.step()

# 7. 梯度清零
optimizer.zero_grad()

# 打印更新后的参数
for name, param in model.named_parameters():
    print(name, param)