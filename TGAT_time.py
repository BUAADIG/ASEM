
# def t2v(tau, f, out_features, w, b, w0, b0, arg=None):
#     if arg:
#         v1 = f(torch.matmul(tau, w) + b, arg)
#     else:
#         #print(w.shape, t1.shape, b.shape)
#         v1 = f(torch.matmul(tau, w) + b)
#     v2 = torch.matmul(tau, w0) + b0
#     #print(v1.shape)
#     return torch.cat([v1, v2], -1)
#
# class SineActivation(nn.Module):
#     def __init__(self, in_features, out_features):
#         super(SineActivation, self).__init__()
#         self.out_features = out_features
#         self.w0 = nn.parameter.Parameter(torch.randn(in_features, 1))
#         self.b0 = nn.parameter.Parameter(torch.randn(1))
#         self.w = nn.parameter.Parameter(torch.randn(in_features, out_features-1))
#         self.b = nn.parameter.Parameter(torch.randn(out_features-1))
#         self.f = torch.sin
#
#     def forward(self, tau):
#         tau = tau.float()
#         return t2v(tau, self.f, self.out_features, self.w, self.b, self.w0, self.b0)
#
# class CosineActivation(nn.Module):
#     def __init__(self, in_features, out_features):
#         super(CosineActivation, self).__init__()
#         self.out_features = out_features
#         self.w0 = nn.parameter.Parameter(torch.randn(in_features, 1))
#         self.b0 = nn.parameter.Parameter(torch.randn(1))
#         self.w = nn.parameter.Parameter(torch.randn(in_features, out_features-1))
#         self.b = nn.parameter.Parameter(torch.randn(out_features-1))
#         self.f = torch.cos
#
#     def forward(self, tau):
#         return t2v(tau, self.f, self.out_features, self.w, self.b, self.w0, self.b0)
#
# if __name__ == "__main__":
#     sineact = SineActivation(1, 64)
#     cosact = CosineActivation(1, 64)
#
#     print(sineact(torch.Tensor([[7]])).shape)
#     print(cosact(torch.Tensor([[7]])).shape)

import torch
import torch.nn as nn


class TimeEmbedding(nn.Module):
    def __init__(self, time_dim):
        super(TimeEmbedding, self).__init__()
        # time_dim should be even, since we need to split it into cos and sin terms
        assert time_dim % 2 == 0, "time_dim must be an even number"

        self.d = time_dim // 2
        # Create trainable parameters for ω1 to ωd
        self.omega = nn.Parameter(torch.randn(self.d))
        self.cos_bias =  nn.Parameter(torch.randn(self.d))
        self.sin_bias = nn.Parameter(torch.randn(self.d))

    def forward(self, T):
        T = T.squeeze(-1)
        omega_ex = self.omega.unsqueeze(0).unsqueeze(0)
        cos_bias = self.cos_bias.unsqueeze(0).unsqueeze(0)  # 不repeat
        sin_bias = self.sin_bias.unsqueeze(0).unsqueeze(0)  # 不repeat
        T_ex = T.unsqueeze(-1)


        # T is the input time, it should be a scalar or tensor
        cos_terms = torch.cos(torch.matmul(T_ex,omega_ex)+cos_bias)  # cos(ω1t), ..., cos(ωdt)
        sin_terms = torch.sin(torch.matmul(T_ex,omega_ex) + sin_bias)  # sin(ω1t), ..., sin(ωdt)
        # Interleave cos and sin terms: [cos(ω1t), sin(ω1t), cos(ω2t), sin(ω2t), ...]

        time_embedding = torch.stack([cos_terms, sin_terms], dim=-1).view(*T.shape, -1)
        # Scale by √(1/d)
        #time_embedding = time_embedding * (1 / self.d ** 0.5)

        return time_embedding