import torch
import torch.nn as nn


class FocalLoss(nn.Module):
    def __init__(self, gamma=2):
        self._gamma = gamma
        super(FocalLoss, self).__init__()

    def forward(self, x, y):
        x = torch.softmax(x, dim=-1)
        p = torch.gather(x, dim=-1, index=y[:, None])
        return -torch.pow(1 - p, self._gamma) * torch.log(p)
