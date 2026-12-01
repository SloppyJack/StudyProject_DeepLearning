import torch
import torch.nn as nn

from scaled_dot_product_attention import (
    scaled_dot_product_attention
)


class CrossAttention(nn.Module):

    def __init__(self, d_x, d_z, d_k, d_v):
        super().__init__()

        self.W_Q = nn.Linear(d_x, d_k, bias=False)
        self.W_K = nn.Linear(d_z, d_k, bias=False)
        self.W_V = nn.Linear(d_z, d_v, bias=False)

    def forward(self, X, Z):

        Q = self.W_Q(X)
        K = self.W_K(Z)
        V = self.W_V(Z)

        Y, A = scaled_dot_product_attention(Q, K, V)

        return Y, A

if __name__ == "__main__":

    X = torch.randn(4, 10, 128)
    Z = torch.randn(4, 64, 256)

    model = CrossAttention(
        d_x=128,
        d_z=256,
        d_k=64,
        d_v=32
    )
    # Q为 4x10x64
    # K为 4x64x64
    # A=Q*K_T为 4x10x64
    # V为 4x64x32
    # Y=AV为 4x10x32

    Y, A = model(X, Z)

    print("X.shape:", X.shape)
    print("Z.shape:", Z.shape)
    print("Y.shape:", Y.shape)
    print("A.shape:", A.shape)