import torch
import torch.nn as nn

from self_attention import SelfAttention


def train_self_attention():

    torch.manual_seed(42)

    # 1. 构造输入数据和目标数据
    X = torch.randn(2, 3, 4)
    target = torch.randn(2, 3, 2)

    # 2. 初始化模型
    model = SelfAttention(
        d_in=4,
        d_k=2,
        d_v=2
    )

    # 3. 均方差损失函数
    criterion = nn.MSELoss()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.1
    )

    # 4. 保存更新前的权重
    W_Q_before = model.W_Q.weight.detach().clone()

    # 5. 前向传播
    Y, A = model(X)

    # 6. 计算损失
    loss = criterion(Y, target)

    # 7. 反向传播
    optimizer.zero_grad()
    loss.backward()

    print("Loss:", loss.item())

    print("W_Q的梯度:")
    print(model.W_Q.weight.grad)

    print("W_K的梯度:")
    print(model.W_K.weight.grad)

    print("W_V的梯度:")
    print(model.W_V.weight.grad)

    print("反向传播后，W_Q是否保持不变:")
    print(torch.equal(W_Q_before, model.W_Q.weight))

    # 8. 更新参数
    optimizer.step()

    print("更新前的W_Q:")
    print(W_Q_before)

    print("更新后的W_Q:")
    print(model.W_Q.weight)

    print("W_Q的变化量:")
    print(model.W_Q.weight - W_Q_before)


if __name__ == "__main__":
    train_self_attention()