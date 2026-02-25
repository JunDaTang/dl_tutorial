import torch
import torch.nn as nn

# 自定义三层神经网络类
class NN_Model(nn.Module):
    # 初始化
    def __init__(self):
        super().__init__()
        # 定义第一个全连接层，并初始化参数
        self.linear1 = nn.Linear(3, 4)
        nn.init.xavier_normal_(self.linear1.weight)
        # 定义第二个全连接层，并初始化参数
        self.linear2 = nn.Linear(4, 4)
        nn.init.kaiming_normal_(self.linear2.weight)
        # 定义输出全连接层
        self.out = nn.Linear(4, 2)

    # 前向传播
    def forward(self, x):
        # 第一个隐藏层
        x = self.linear1(x)
        x = torch.tanh(x)
        # 第二个隐藏层
        x = self.linear2(x)
        x = torch.relu(x)
        # 输出层
        x = self.out(x)
        y = torch.softmax(x, dim=1)
        return y

# 测试
if __name__ == '__main__':

    # 定义设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 1. 定义数据
    x = torch.randn(10, 3, device=device)
    # 2. 创建模型
    model = NN_Model().to(device)
    # 3. 前向传播（预测）
    y_pred = model(x)

    print("预测输出分类概率：", y_pred)

    # 查看模型参数
    print()
    print("=============查看模型参数============")

    # 1. 逐层逐个查看
    print(model.linear1.weight)
    print(model.linear1.bias)
    print(model.linear2.weight)
    print(model.linear2.bias)
    print(model.out.weight)
    print(model.out.bias)

    print()
    print("=============查看模型参数============")
    # 2. 调用model.parameters()查看所有参数
    for param in model.parameters():
        print(param)

    print()
    print("=============查看模型参数============")
    # 3. 调用model.named_parameters()查看所有参数
    for name, param in model.named_parameters():
        print(name, param)

    print()
    print("=============查看模型参数============")
    # 4. 调用model.state_dict()查看参数字典
    print(model.state_dict())

    from torchsummary import summary

    summary(model, input_size=(3,), batch_size=10, device=device)