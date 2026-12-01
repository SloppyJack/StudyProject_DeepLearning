import torch
import torch.nn as nn

from scaled_dot_product_attention import (
    scaled_dot_product_attention
)


class SelfAttention(nn.Module):

    def __init__(self, d_in, d_k, d_v):
        super().__init__()

        self.W_Q = nn.Linear(d_in, d_k, bias=False)
        self.W_K = nn.Linear(d_in, d_k, bias=False)
        self.W_V = nn.Linear(d_in, d_v, bias=False)

    def forward(self, X):

        Q = self.W_Q(X)
        K = self.W_K(X)
        V = self.W_V(X)

        Y, A = scaled_dot_product_attention(Q, K, V)

        return Y, A

if __name__ == "__main__":

    X = torch.randn(8, 16, 128)

    model = SelfAttention(
        d_in=128,
        d_k=64,
        d_v=32
    )

    Y, A = model(X)

    print("X.shape:", X.shape)
    print("Y.shape:", Y.shape)
    print("A.shape:", A.shape)

    print("模型参数：")

    for name, param in model.named_parameters():
        print(name, param.shape)