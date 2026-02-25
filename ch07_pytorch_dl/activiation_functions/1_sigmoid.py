import torch
import matplotlib.pyplot as plt

x = torch.linspace(-10, 10, 1000, requires_grad=True)
y = torch.sigmoid(x)

# 画图
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
# 原函数图像
ax[0].plot(x.data, y.data, color='purple')
ax[0].set_title('sigmoid(x)')

ax[0].axhline(y=1, color='gray', linewidth=1, alpha=0.7)
ax[0].axhline(y=0.5, color='gray', linewidth=1, alpha=0.7)

ax[0].spines['top'].set_visible(False)
ax[0].spines['right'].set_visible(False)
ax[0].spines['left'].set_position("zero")
ax[0].spines['bottom'].set_position("zero")

# 反向传播计算梯度，x的梯度就是导数值
y.sum().backward()

# 导函数图像
ax[1].plot(x.data, x.grad, color='purple')
ax[1].set_title("sigmoid'(x)")
ax[1].spines['top'].set_visible(False)
ax[1].spines['right'].set_visible(False)
ax[1].spines['left'].set_position("zero")
ax[1].spines['bottom'].set_position("zero")

plt.show()