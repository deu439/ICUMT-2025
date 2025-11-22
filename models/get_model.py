from .resnet1d import ResNet1D, ResidualBlock1d
from .resnet3d import ResNet3D, ResidualBlock3d
from .unet_model import UNet
from .transformer import Transformer


def get_model(cfg):
    if cfg.type == 'resnet1d':
        model = ResNet1D(ResidualBlock1d, layers=cfg.layers, block_channels=cfg.block_channels, in_channels=1, num_classes=cfg.num_classes)
    elif cfg.type == 'resnet3d':
        model = ResNet3D(ResidualBlock3d, layers=cfg.layers, block_channels=cfg.block_channels, in_channels=1, num_classes=cfg.num_classes)
    elif cfg.type == 'unet':
        model = UNet(n_channels=cfg.num_channels, n_classes=cfg.num_classes)
    elif cfg.type == 'transformer':
        model = Transformer(vocab_size=cfg.vocab_size, n_embd=cfg.n_embd, n_head=cfg.n_head, n_block=cfg.n_block, n_classes=cfg.num_classes)

    else:
        raise NotImplementedError(cfg.type)
    return model
