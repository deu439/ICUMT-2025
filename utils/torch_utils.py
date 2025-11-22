import math
import random
import shutil

import numpy as np
import torch
from torch.optim import Optimizer
from torch.utils.data import Sampler
from typing import Sequence, Iterator, Optional


def init_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def weight_parameters(module):
    return [param for name, param in module.named_parameters() if 'weight' in name]


def bias_parameters(module):
    return [param for name, param in module.named_parameters() if 'bias' in name]


def load_checkpoint(model_path, device):
    weights = torch.load(model_path, map_location=device)
    epoch = None
    if 'epoch' in weights:
        epoch = weights.pop('epoch')
    if 'state_dict' in weights:
        state_dict = (weights['state_dict'])
    else:
        state_dict = weights
    return epoch, state_dict


def save_checkpoint(save_path, states, file_prefixes, is_best, filename='ckpt.pth.tar'):
    def run_one_sample(save_path, state, prefix, is_best, filename):
        torch.save(state, save_path / '{}_{}'.format(prefix, filename))
        if is_best:
            shutil.copyfile(save_path / '{}_{}'.format(prefix, filename),
                            save_path / '{}_model_best.pth.tar'.format(prefix))

    if not isinstance(file_prefixes, str):
        for (prefix, state) in zip(file_prefixes, states):
            run_one_sample(save_path, state, prefix, is_best, filename)

    else:
        run_one_sample(save_path, states, file_prefixes, is_best, filename)


def restore_model(model, pretrained_file, device='cuda'):
    epoch, weights = load_checkpoint(pretrained_file, device)
    print("Loading model from epoch: ", epoch)

    model_keys = set(model.state_dict().keys())
    weight_keys = set(weights.keys())

    # load weights by name
    weights_not_in_model = sorted(list(weight_keys - model_keys))
    model_not_in_weights = sorted(list(model_keys - weight_keys))
    if len(model_not_in_weights):
        print('Warning: There are weights in model but not in pre-trained.')
        for key in (model_not_in_weights):
            print(key)
            weights[key] = model.state_dict()[key]
    if len(weights_not_in_model):
        print('Warning: There are pre-trained weights not in model.')
        for key in (weights_not_in_model):
            print(key)
        from collections import OrderedDict
        new_weights = OrderedDict()
        for key in model_keys:
            new_weights[key] = weights[key]
        weights = new_weights

    model.load_state_dict(weights)
    return model


class AdamW(Optimizer):
    """Implements AdamW algorithm.

    It has been proposed in `Fixing Weight Decay Regularization in Adam`_.

    Arguments:
        params (iterable): iterable of parameters to optimize or dicts defining
            parameter groups
        lr (float, optional): learning rate (default: 1e-3)
        betas (Tuple[float, float], optional): coefficients used for computing
            running averages of gradient and its square (default: (0.9, 0.999))
        eps (float, optional): term added to the denominator to improve
            numerical stability (default: 1e-8)
        weight_decay (float, optional): weight decay (L2 penalty) (default: 0)

    .. Fixing Weight Decay Regularization in Adam:
    https://arxiv.org/abs/1711.05101
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0):
        defaults = dict(lr=lr, betas=betas, eps=eps,
                        weight_decay=weight_decay)
        super(AdamW, self).__init__(params, defaults)

    def step(self, closure=None):
        """Performs a single optimization step.

        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad.data
                if grad.is_sparse:
                    raise RuntimeError(
                        'AdamW does not support sparse gradients, please consider SparseAdam instead')

                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    state['step'] = 0
                    # Exponential moving average of gradient values
                    state['exp_avg'] = torch.zeros_like(p.data)
                    # Exponential moving average of squared gradient values
                    state['exp_avg_sq'] = torch.zeros_like(p.data)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                beta1, beta2 = group['betas']

                state['step'] += 1

                # according to the paper, this penalty should come after the bias correction
                # if group['weight_decay'] != 0:
                #     grad = grad.add(group['weight_decay'], p.data)

                # Decay the first and second moment running average coefficient
                exp_avg.mul_(beta1).add_(1 - beta1, grad)
                exp_avg_sq.mul_(beta2).addcmul_(1 - beta2, grad, grad)

                denom = exp_avg_sq.sqrt().add_(group['eps'])

                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                step_size = group['lr'] * math.sqrt(bias_correction2) / bias_correction1

                p.data.addcdiv_(-step_size, exp_avg, denom)

                if group['weight_decay'] != 0:
                    p.data.add_(-group['weight_decay'], p.data)

        return loss


class BlockShuffleSampler(Sampler[int]):
    """
    Iterates over indices in block-sized chunks whose **order of blocks** is
    randomly permuted each epoch.

    Args
    ----
    data_source : Sequence
        Any object that implements `__len__`, e.g. Dataset.
    block_size : int
        Number of consecutive samples that form one block.
    shuffle_within_block : bool, default=False
        If True, each block is also shuffled internally.
    drop_last : bool, default=False
        If True, an incomplete final block is discarded.
    generator : torch.Generator | None
        RNG to control reproducibility.  If None, a new generator is created.
    """

    def __init__(
            self,
            data_source: Sequence,
            block_size: int,
            *,
            shuffle_within_block: bool = False,
            drop_last: bool = False,
            generator: Optional[torch.Generator] = None,
    ) -> None:
        if block_size <= 0:
            raise ValueError("`block_size` must be a positive integer.")
        self.data_source = data_source
        self.block_size = block_size
        self.shuffle_within_block = shuffle_within_block
        self.drop_last = drop_last
        self.generator = generator or torch.Generator()

    def __iter__(self) -> Iterator[int]:
        n = len(self.data_source)

        # Slice dataset indices into sequential blocks
        blocks: list[list[int]] = [
            list(range(i, min(i + self.block_size, n)))
            for i in range(0, n, self.block_size)
        ]

        # Optionally remove a short tail block
        if self.drop_last and len(blocks[-1]) < self.block_size:
            blocks.pop()

        # Randomly permute the **order** of blocks
        perm = torch.randperm(len(blocks), generator=self.generator).tolist()
        blocks = [blocks[i] for i in perm]

        # Optionally shuffle *inside* each block as well
        if self.shuffle_within_block:
            for block in blocks:
                order = torch.randperm(len(block), generator=self.generator).tolist()
                block[:] = [block[i] for i in order]

        # Yield all indices, block after block
        for block in blocks:
            for idx in block:
                yield idx

    def __len__(self) -> int:  # type: ignore[override]
        n = len(self.data_source)
        if self.drop_last:
            return (n // self.block_size) * self.block_size
        return n


if __name__ == '__main__':
    from torch.utils.data import TensorDataset, DataLoader

    # Fake dataset with 23 samples
    data = TensorDataset(torch.arange(25))
    sampler = BlockShuffleSampler(
        data, block_size=5, shuffle_within_block=False, drop_last=False
    )

    loader = DataLoader(data, batch_size=1, sampler=sampler)

    for epoch in range(2):
        print(f"\nEpoch {epoch}:")
        for batch in loader:
            print(batch[0].item(), end=" ")