import torch
import matplotlib.pyplot as plt
from torch import nn, optim     # 神经网络和优化器
from torch.utils.data import TensorDataset, DataLoader  # 数据集和数据加载器

# 1. 准备数据
# 1.1 根据线性规律生成随机样本点（x, y）
x = torch.randn(100, 1)
# 预设真实的线性参数
w = torch.tensor([2.5])
b = torch.tensor([5.2])
# 随机噪声
noise = torch.randn(100, 1) * 0.5
# 拟合目标y
y = w * x + b + noise

# 1.2 构建数据集
dataset = TensorDataset(x, y)

# 1.3 构造数据加载器
dataloader = DataLoader(dataset, batch_size=10, shuffle=True)

# 2. 构建模型（神经网络的线性层）
model = nn.Linear(1, 1)

# 3. 定义损失函数和优化器
loss = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.001)

# 4. 模型训练
epochs = 200
loss_list = []

# 循环迭代，训练epochs轮次
for epoch in range(epochs):
    total_loss = 0
    iter_num = 0
    # 迭代遍历训练数据集里的每个批次
    for x_batch, y_batch in dataloader:
        # 4.1 前向传播，计算输出（预测）
        y_pred = model(x_batch)
        # 4.2 计算损失
        loss_value = loss(y_pred, y_batch)
        # 4.3 反向传播，计算梯度
        loss_value.backward()
        # 4.4 更新参数
        optimizer.step()
        # 4.5 梯度清零
        optimizer.zero_grad()

        total_loss += loss_value.item()
        iter_num += 1

    # 添加本轮平均损失
    loss_list.append(total_loss / iter_num)

# 打印参数
print("斜率：", model.weight)
print("截距：", model.bias)

# 画图
fig, ax = plt.subplots(1, 2, figsize=(12, 4))

# 平均训练误差随epoch的变化
ax[0].plot(loss_list)
ax[0].set_xlabel('epoch')
ax[0].set_ylabel('loss')

# x = x.detach().numpy()
# y = y.detach().numpy()

# 散点图和拟合直线
ax[1].scatter(x, y)
# y_hat = model(x)
y_hat = model.weight.item() * x + model.bias.item()
ax[1].plot(x, y_hat, color='red')
plt.show()