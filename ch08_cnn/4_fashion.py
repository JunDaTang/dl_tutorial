import torch
from torch import nn, optim
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader

# 1. 创建数据集
# 1.1 从文件读取数据
fashion_train = pd.read_csv('../data/fashion-mnist_train.csv')
fashion_test = pd.read_csv('../data/fashion-mnist_test.csv')

# 1.2 分离特征和标签
x_train = fashion_train.iloc[:, 1:].values
y_train = fashion_train.iloc[:, 0].values
x_test = fashion_test.iloc[:, 1:].values
y_test = fashion_test.iloc[:, 0].values
print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)

# 1.3 转换为图像数据的张量形式
x_train = torch.tensor(x_train, dtype=torch.float).reshape(-1, 1, 28, 28)
x_test = torch.tensor(x_test, dtype=torch.float).reshape(-1, 1, 28, 28)
y_train = torch.tensor(y_train, dtype=torch.int64)
y_test = torch.tensor(y_test, dtype=torch.int64)
print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)

# plt.imshow(x_train[12345, 0], cmap='gray')
# plt.show()
# print(y_train[12345])

# 1.4 构建数据集
train_dataset = TensorDataset(x_train, y_train)
test_dataset = TensorDataset(x_test, y_test)

# 2. 构建CNN模型
model = nn.Sequential(
    nn.Conv2d(1, 6, kernel_size=5, padding=2),
    nn.Sigmoid(),
    nn.AvgPool2d(kernel_size=2, stride=2),

    nn.Conv2d(6, 16, kernel_size=5),
    nn.Sigmoid(),
    nn.AvgPool2d(kernel_size=2, stride=2),

    nn.Flatten(),
    nn.Linear(16 * 5 * 5, 120),
    nn.Sigmoid(),

    nn.Linear(120, 84),
    nn.Sigmoid(),

    nn.Linear(84, 10),
)

# 给模型一个输入数据，做前向传播
x = torch.rand(1, 1, 28, 28)

for layer in model:
    x = layer(x)
    print(f'{layer.__class__.__name__:<12}: output shape: {x.shape}')

# 3. 初始化相关操作
# 3.1 初始化模型参数
def init_weights(layer):
    if isinstance(layer, nn.Linear) or isinstance(layer, nn.Conv2d):
        nn.init.xavier_uniform_(layer.weight)
model.apply(init_weights)

# 3.2 将模型加载到设备上
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# 3.3 定义超参数
lr = 0.01
batch_size = 256
epoch_num = 20

# 3.4 创建数据加载器
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size)


# 4. 定义优化器和损失函数
optimizer = optim.Adam(model.parameters(), lr=lr)
loss = nn.CrossEntropyLoss()    # 交叉熵误差损失函数

# 5. 模型训练和测试（验证）
for epoch in range(epoch_num):
    # 5.1 训练：开启训练模式
    model.train()

    train_loss = 0  # 累加训练总损失
    train_correct_num = 0   # 累加训练预测准确数量

    for i, (X, y) in enumerate(train_loader):
        X, y = X.to(device), y.to(device)
        # 5.1.1 前向传播
        output = model(X)
        # 5.1.2 计算损失
        loss_value = loss(output, y)
        # 5.1.3 反向传播，计算梯度
        loss_value.backward()
        # 5.1.4 参数更新
        optimizer.step()
        # 5.1.5 梯度清零
        optimizer.zero_grad()

        train_loss += loss_value.item() * X.shape[0]
        # 得到预测分类标签
        y_pred = output.argmax(dim=1)
        train_correct_num += y_pred.eq(y).sum().item()

        # 打印进度条
        print(f"\repoch: {epoch+1:0>2}[{'=' * int((i+1) / len(train_loader) * 50):<50}]", end='')

    # 本轮训练完毕，计算平均损失和预测准确率
    this_loss = train_loss / len(train_dataset)
    this_train_acc = train_correct_num / len(train_dataset)

    # 5.2 验证过程
    model.eval()

    test_correct_num = 0

    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(device), y.to(device)
            output = model(X)   # 前向传播
            y_pred = output.argmax(dim=1)   # 预测分类标签
            test_correct_num += y_pred.eq(y).sum().item()
    # 遍历验证集结束，计算准确率
    this_test_acc = test_correct_num / len(test_dataset)

    print(f"train loss: {this_loss:.6f}, train acc: {this_train_acc:.6f}, test acc: {this_test_acc:.6f}")

# 6. 预测
test_img = x_test[666, 0]   # 原始图像数据
plt.imshow(test_img, cmap='gray')
plt.show()

test_data = x_test[666].unsqueeze(0).to(device) # 输入数据
test_label = y_test[666]    # 真实分类标签

print("真实分类标签：", test_label)

# 模型前向传播，预测分类
output = model(test_data)
pred_label = output.argmax(dim=1)
print("预测分类标签：", pred_label)

