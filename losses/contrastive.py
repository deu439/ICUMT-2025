
import torch.utils.data
import torch.nn as nn


class ContrastiveLoss(nn.Module):

    def __init__(self, margin):
        super().__init__()
        self.margin = margin

    def forward(self, x1, x2, label):
        pdist = (x1 - x2).pow(2).sum(1)
        # loss = torch.sum(label * pdist) + torch.sum((1 - label) * torch.clamp(self.margin - pdist, min=0.0))
        loss = torch.sum((label * pdist) + (1 - label) * torch.clamp(self.margin - pdist, min=0.0))
        return loss # , torch.sqrt(pdist.detach())
