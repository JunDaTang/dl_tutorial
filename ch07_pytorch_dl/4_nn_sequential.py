import torch
import torch.nn as nn
from torchsummary import summary    # 查看模型结构和参数数量

# 1. 定义输入数据
x = torch.randn(10, 3)

# 2. 创建神经网络模型
model = nn.Sequential(
    nn.Linear(3, 4),
    nn.Tanh(),
    nn.Linear(4, 4),
    nn.ReLU(),
    nn.Linear(4, 2),
    nn.Softmax(dim=1),
)

# 3. 模型参数初始化
def init_params(layer):
    # 判断如果是线性层，就做参数初始化
    if isinstance(layer, nn.Linear):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.constant_(layer.bias, 0.01)

model.apply(init_params)

# 4. 前向传播，预测
y_pred = model(x)
print("预测输出：", y_pred)

summary(model, (3, ), batch_size=10, device='cpu')