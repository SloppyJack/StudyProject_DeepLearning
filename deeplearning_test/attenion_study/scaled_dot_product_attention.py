import torch
import math

def scaled_dot_product_attention(Q, K, V):
    d_k = K.shape[-1]
    E = Q @ K.transpose(-2, -1) / math.sqrt(d_k)
    A = torch.softmax(E, dim=-1)
    Y = A @ V

    return Y, A