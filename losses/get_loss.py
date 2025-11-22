import torch
import torch.nn as nn

from .chi_squared import ChiSquaredLoss
from .contrastive import ContrastiveLoss
from .focal_loss import FocalLoss


def get_loss(cfg, train_loader, _log):

    # Compute loss weights
    weight = torch.ones(cfg.num_classes) / cfg.num_classes
    if cfg.weighted:
        # Iterate through dataset to get label frequencies
        weight = torch.zeros(cfg.num_classes, dtype=torch.float32)
        for i_step, (spectra, ids, *_) in enumerate(train_loader):
            ids = ids.ravel()
            weight += torch.bincount(ids, minlength=cfg.num_classes)

        # Compute weight for labels that were observed at least once
        mask = weight > 0
        if any(mask == 0):
            _log.warning("Labels " + str(torch.nonzero(~mask).flatten().tolist()) + " have zero weight!")
        weight[mask] = 1 / weight[mask]
        weight /= torch.sum(weight)

    if cfg.type == 'cross_entropy':
        loss = nn.CrossEntropyLoss(reduction='sum', weight=weight)
    elif cfg.type == 'focal_loss':
        loss = FocalLoss(gamma=cfg.gamma)
    elif cfg.type == 'chi_squared':
        loss = ChiSquaredLoss()
    elif cfg.type == 'contrastive':
        loss = ContrastiveLoss(margin=cfg.margin)
    else:
        raise NotImplementedError(cfg.type)
    return loss
