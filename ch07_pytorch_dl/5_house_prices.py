import torch
from torch import nn, optim
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split    # 划分数据集
from sklearn.preprocessing import StandardScaler, OneHotEncoder     # 标准化和独热编码
from sklearn.compose import ColumnTransformer       # 列转换器
from sklearn.impute import SimpleImputer        # 处理缺失值
from sklearn.pipeline import Pipeline           # 管道操作

from torch.utils.data import TensorDataset, DataLoader      # 数据集和数据加载器

# 1. 构建数据集，包括特征工程，转换成TensorDataset返回
def create_dataset():
    # 1.1 读取数据
    data = pd.read_csv("../data/house_prices.csv")
    # 1.2 去除无关特征
    data.drop(["Id"], axis=1, inplace=True)
    # 1.3 拆分特征和目标
    X = data.drop("SalePrice", axis=1)
    y = data["SalePrice"]
    # 1.4 划分训练集和测试集
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(x_train.shape, x_test.shape, y_train.shape, y_test.shape)

    # 1.5 特征工程（特征转换）
    # 1.5.1 筛选分组：数值型特征和类别型特征
    numerical_features = X.select_dtypes(exclude="object").columns
    categorical_features = X.select_dtypes(include="object").columns
    # 1.5.2 针对不同类型的特征，构建管道操作
    numeric_transformer = Pipeline(steps=[
        ('fillna', SimpleImputer(strategy='mean')),     # 缺失值填充，均值
        ('std', StandardScaler())   # 标准化
    ])
    categorical_transformer = Pipeline(steps=[
        ('fillna', SimpleImputer(strategy='constant', fill_value='NaN')),   # 缺失值填充，特定字符串
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))      # 独热编码
    ])
    # 1.5.3 构建列转换器
    columnTransformer = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])
    # 1.5.4 执行特征转换
    x_train = columnTransformer.fit_transform(x_train)
    x_test = columnTransformer.transform(x_test)
    # 1.5.5 将稀疏矩阵的压缩表示转换为稠密矩阵形式
    # x_train = x_train.toarray()
    # x_test = x_test.toarray()
    print(x_train.shape, x_test.shape)

    # 1.6 构建TensorDataset数据集
    train_dataset = TensorDataset(torch.Tensor(x_train), torch.Tensor(y_train.values))
    test_dataset = TensorDataset(torch.Tensor(x_test), torch.Tensor(y_test.values))

    return train_dataset, test_dataset, x_train.shape[1]

train_dataset, test_dataset, feature_num = create_dataset()
print(feature_num)

# 2. 创建模型
model = nn.Sequential(
    nn.Linear(feature_num, 128),    # 隐藏层，输出特征 128
    nn.BatchNorm1d(128),    # BN 层
    nn.ReLU(),
    nn.Dropout(0.2),        # Dropout 层
    nn.Linear(128, 1),  # 输出层
)

# 3. 初始化相关操作
# 3.1 初始化模型参数
def init_weights(layer):
    if isinstance(layer, nn.Linear):
        nn.init.kaiming_normal_(layer.weight)
model.apply(init_weights)

# 3.2 将模型加载到设备上
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# 3.3 定义超参数
lr = 0.1
batch_size = 64
epoch_num = 200

# 3.4 创建数据加载器
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

# 4. 定义优化器和损失函数
optimizer = optim.Adam(model.parameters(), lr=lr)

# 自定义损失函数
def log_rmse(pred, target):
    # 限制预测输出范围，[1, +inf)
    pred = torch.clamp(pred, 1., float("inf"))
    mse = nn.MSELoss()
    mse_loss_value = mse( torch.log(pred), torch.log(target))
    return torch.sqrt(mse_loss_value)

# 5. 模型训练和验证
train_loss_list = []
test_loss_list = []
# 分轮次epoch进行迭代
for epoch in range(epoch_num):

    # 5.1 训练：开启训练模式
    model.train()

    train_loss_total = 0    # 累加训练总损失

    # 按批次进行训练
    for X, y in train_loader:
        # 将小批次数据加载到设备
        X, y = X.to(device), y.to(device)
        # 5.1.1 前向传播，得到预测输出
        y_pred = model(X)
        # 5.1.2 计算损失
        loss_value = log_rmse(y_pred.squeeze(), y)
        # 5.1.3 反向传播，计算梯度
        loss_value.backward()
        # 5.1.4 更新参数
        optimizer.step()
        # 5.1.5 梯度清零
        optimizer.zero_grad()

        # 累加损失
        train_loss_total += loss_value.item() * X.shape[0]
    # 本轮训练结束，计算所有训练数据的平均损失
    this_train_loss = train_loss_total / len(train_dataset)
    train_loss_list.append(this_train_loss)

    # 5.2 模型验证：开启验证模式
    model.eval()

    # 计算验证误差
    test_loss_total = 0

    # 按批次进行测试
    with torch.no_grad():   # 关闭梯度计算
        for X, y in test_loader:
            # 将小批次数据加载到设备
            X, y = X.to(device), y.to(device)
            # 5.2.1 前向传播，得到预测输出
            y_pred = model(X)
            # 5.2.2 计算损失
            loss_value = log_rmse(y_pred.squeeze(), y)

            # 累加损失
            test_loss_total += loss_value.item() * X.shape[0]
    # 遍历测试集结束，计算所有测试数据的平均损失
    this_test_loss = test_loss_total / len(test_dataset)
    test_loss_list.append(this_test_loss)

    # 5.3 打印训练损失和验证损失
    print(f"epoch:{epoch + 1}\t train loss: {this_train_loss:.6f}\t test loss: {this_test_loss:.6f}")

# 画图
plt.plot(train_loss_list, label='train loss', color='blue', linewidth=3)
plt.plot(test_loss_list, label='test loss', color='red', linestyle='--', linewidth=2)
plt.legend(loc='best')
plt.show()