import torch
import torch.nn as nn


class ResidualBlock3d(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(ResidualBlock3d, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=(3, 1, 1), stride=(stride, 1, 1), padding=(1, 0, 0), bias=False),
            nn.BatchNorm3d(out_channels),
            nn.LeakyReLU())
        self.conv2 = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, kernel_size=(3, 1, 1), stride=1, padding=(1, 0, 0), bias=False),
            nn.BatchNorm3d(out_channels))
        self.downsample = downsample
        self.relu = nn.LeakyReLU()
        self.out_channels = out_channels

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        if self.downsample:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out


class ResNet3D(nn.Module):
    def __init__(self, block, layers=[2, 2, 2, 2], block_channels=[64, 128, 256, 512], in_channels=1, num_classes=10):
        super(ResNet3D, self).__init__()
        self.inplanes = 64
        #self.conv1_1x1 = nn.Conv3d(in_channels, 64, kernel_size=(7, 1, 1), stride=(2, 1, 1), padding=(3, 0, 0), bias=False)
        self.conv1_3x3 = nn.Conv3d(in_channels, 64, kernel_size=(7, 3, 3), stride=(2, 1, 1), padding=(3, 0, 0), bias=False)
        self.conv1_act = nn.Sequential(nn.BatchNorm3d(64), nn.LeakyReLU())
        self.maxpool = nn.MaxPool3d(kernel_size=(3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0))
        self.layer0 = self._make_layer(block, block_channels[0], layers[0], stride=1)
        self.layer1 = self._make_layer(block, block_channels[1], layers[1], stride=2)
        self.layer2 = self._make_layer(block, block_channels[2], layers[2], stride=2)
        self.layer3 = self._make_layer(block, block_channels[3], layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool3d((1, None, None))    # Retain the same height, width
        self.conv1x1 = nn.Conv2d(self.layer3[-1].out_channels, num_classes, kernel_size=1, stride=1, padding=0)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv3d(self.inplanes, planes, kernel_size=1, stride=(stride, 1, 1), bias=False),
                nn.BatchNorm3d(planes),
            )
        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        b, d, h, w = x.size()
        x = x.view(b, 1, d, h, w)

        #self.conv1_3x3.weight.data[:, :, :, 1, 1] = 0    # Middle value of the kernel is implemented by the 1x1 part
        # Dropout
        #if self.training and torch.rand(1) < 1.0:
        #    x = self.conv1_1x1(x)[:, :, :, 1:-1, 1:-1]
        #else:
        #x = self.conv1_1x1(x)[:, :, :, 1:-1, 1:-1] + self.conv1_3x3(x)
        x = self.conv1_3x3(x)
        x = self.conv1_act(x)
        x = self.maxpool(x)
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.avgpool(x)
        shape = list(x.shape)
        x = x.view(shape[0:2] + shape[3:])
        x = self.conv1x1(x)

        return x

    def num_parameters(self):
        return sum([p.data.nelement() if p.requires_grad else 0 for p in self.parameters()])

    def init_weights(self):
        def init_module_deterministic(layer):
            if isinstance(layer, nn.Conv3d):
                nn.init.constant_(layer.weight, 1.0)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0.0)

            if isinstance(layer, nn.Conv2d):
                nn.init.constant_(layer.weight, 1.0)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0.0)

        def init_module(layer):
            if isinstance(layer, nn.Conv3d):
                nn.init.kaiming_normal_(layer.weight)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0.0)

            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0.0)

        self.apply(fn=init_module)

