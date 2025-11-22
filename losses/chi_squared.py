import torch
import torch.nn as nn


class ChiSquaredLoss(nn.Module):
    def __init__(self):
        super(ChiSquaredLoss, self).__init__()

    def forward(self, x, y):
        x = torch.softmax(x, dim=-1)
        return torch.sum(torch.square(x - y) / (x + y + 1e-6))
