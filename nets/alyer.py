

# we borrowed a part of the following code:
# https://github.com/quark0/darts

import torch
import torch.nn as nn
import torch.nn.functional as F


## Operation layer
class OperationLayer(nn.Module):
    def __init__(self, C, stride):
        super(OperationLayer, self).__init__()
        self._ops = nn.ModuleList()
        for o in Operations:
            op = OPS[o](C, stride, False)
            self._ops.append(op)

        self._out = nn.Sequential(nn.ReflectionPad2d(1),
                                  nn.Conv2d(C * len(Operations), C, 3, 1, padding=0, bias=False),
                                  nn.ReLU())

    def forward(self, x, weights):
        weights = weights.transpose(1, 0)
        states = []
        for w, op in zip(weights, self._ops):
            states.append(op(x) * w.view([-1, 1, 1, 1]))
        return self._out(torch.cat(states[:], dim=1))


## a Group of operation layers
class GroupOLs(nn.Module):
    def __init__(self, steps, C):
        super(GroupOLs, self).__init__()
        self.preprocess = ReLUConv(C, C, 1, 1, 0)
        self._steps = steps
        self._ops = nn.ModuleList()
        self.relu = nn.ReLU()
        stride = 1

        for _ in range(self._steps):
            op = OperationLayer(C, stride)
            self._ops.append(op)

        self.out = ReLUConv(C, C, 3, 1, 1)

    def forward(self, s0, weights):
        s0 = self.preprocess(s0)
        for i in range(self._steps):
            res = s0
            s0 = self._ops[i](s0, weights[:, i, :])
            s0 = self.relu(s0 + res)
        return s0, self.out(s0)


## Operation-wise Attention Layer (OWAL)
class OALayer(nn.Module):
    def __init__(self, channel, k, num_ops):
        super(OALayer, self).__init__()
        self.k = k
        self.num_ops = num_ops
        self.output = k * num_ops
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.ca_fc = nn.Sequential(
            nn.Linear(channel, self.output * 2),
            nn.ReLU(),
            nn.Linear(self.output * 2, self.k * self.num_ops))

    def forward(self, x):
        y = self.avg_pool(x)
        y = y.view(x.size(0), -1)
        y = self.ca_fc(y)
        y = y.view(-1, self.k, self.num_ops)
        return y


class ALayer(nn.Module):
    def __init__(self, C, layer_num=1, steps=4):
        super(ALayer, self).__init__()
        self._C = C
        self._layer_num = layer_num
        self._steps = steps
        self.num_ops = len(Operations)
        self.C_in = self._C * self.num_ops
        self.kernel_size = 3
        # Feature Extraction Block
        self.FEB = nn.Sequential(ConvBNReLU(3, self.C_in, 7, 1, 3, True),
                                 # ConvBNReLU(self.C_in, self.C_in, self.kernel_size, 1, 1, True),
                                 # ConvBNReLU(self.C_in, self.C_in, self.kernel_size, 1, 1, True),
                                 # ConvBNReLU(self.C_in, self.C_in, self.kernel_size, 1, 1, True),
                                 # ConvBNReLU(self.C_in, self.C_in, self.kernel_size, 1, 1, True),
                                 ReLUConv(self.C_in, self._C, 3, 1, 1))

        # a stack of operation-wise attention layers
        self.layers = nn.ModuleList()
        for _ in range(self._layer_num):
            attention = OALayer(self._C, self._steps, self.num_ops)
            self.layers += [attention]
            layer = GroupOLs(steps, self._C)
            self.layers += [layer]

        # Output layer
        self.OutLayer = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(self._C * (self._layer_num + 1), self._C, self.kernel_size, padding=0, bias=False),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(self._C, 3, self.kernel_size, padding=0, bias=False),
            nn.Tanh()
        )

    def forward(self, input):
        temp_list = list()
        s0 = self.FEB(input)
        temp_list.append(s0)
        for _, layer in enumerate(self.layers):
            if isinstance(layer, OALayer):
                weights = layer(s0)
                weights = F.softmax(weights, dim=-1)
            else:
                s0, out = layer(s0, weights)
                temp_list.append(out)

        logits = self.OutLayer(torch.cat(temp_list, dim=1))
        return logits

    def save_features(self, layer, path):
        import os
        import cv2
        if not os.path.exists(path):
            os.makedirs(path)
        b, c, h, w = layer.size()
        for ele in range(c):
            temp_f = layer[0, ele, :, :]
            temp_f = (temp_f + 1) / 2 * 255
            result_path = os.path.join(path, str(ele) + ".png")
            cv2.imwrite(result_path, temp_f.data.cpu().numpy())


class UnderDiscriminator(nn.Module):
    def __init__(self, ndf=64):
        super(UnderDiscriminator, self).__init__()
        layers = []
        layers.append(nn.Conv2d(in_channels=3 * 2, out_channels=ndf, kernel_size=4, stride=2, padding=1))
        layers.append(nn.LeakyReLU(0.2))
        layers.append(nn.Conv2d(in_channels=ndf, out_channels=ndf * 2, kernel_size=4, stride=2, padding=1))
        layers.append(nn.LeakyReLU(0.2))
        layers.append(nn.Conv2d(in_channels=ndf * 2, out_channels=ndf * 4, kernel_size=4, stride=2, padding=1))
        layers.append(nn.LeakyReLU(0.2))
        layers.append(nn.Conv2d(in_channels=ndf * 4, out_channels=ndf * 8, kernel_size=4, stride=1, padding=1))
        layers.append(nn.LeakyReLU(0.2))
        layers.append(nn.Conv2d(in_channels=ndf * 8, out_channels=1, kernel_size=4, stride=1, padding=1))
        layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)



































Operations = [
    'sep_conv_1x1',
    'sep_conv_3x3',
    'sep_conv_5x5',
    'sep_conv_7x7',
    # 'dil_conv_3x3',
    # 'dil_conv_5x5',
    # 'dil_conv_7x7',
    # 'avg_pool_3x3'
]

OPS = {
    # 'avg_pool_3x3' : lambda C, stride, affine: nn.AvgPool2d(3, stride=stride, padding=1, count_include_pad=False),
    'sep_conv_1x1' : lambda C, stride, affine: SepConv(C, C, 1, stride, 0, affine=affine),
    'sep_conv_3x3' : lambda C, stride, affine: SepConv(C, C, 3, stride, 1, affine=affine),
    'sep_conv_5x5' : lambda C, stride, affine: SepConv(C, C, 5, stride, 2, affine=affine),
    'sep_conv_7x7' : lambda C, stride, affine: SepConv(C, C, 7, stride, 3, affine=affine),
    # 'dil_conv_3x3' : lambda C, stride, affine: DilConv(C, C, 3, stride, 2, 2, affine=affine),
    # 'dil_conv_5x5' : lambda C, stride, affine: DilConv(C, C, 5, stride, 4, 2, affine=affine),
    # 'dil_conv_7x7' : lambda C, stride, affine: DilConv(C, C, 7, stride, 6, 2, affine=affine),
}


class ReLUConvBN(nn.Module):
    def __init__(self, C_in, C_out, kernel_size, stride, padding, affine=True):
        super(ReLUConvBN, self).__init__()
        self.op = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(C_in, C_out, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(C_out, affine=affine))

    def forward(self, x):
        return self.op(x)


class ConvBNReLU(nn.Module):
    def __init__(self, C_in, C_out, kernel_size, stride, padding, affine=True):
        super(ConvBNReLU, self).__init__()
        self.op = nn.Sequential(
            nn.ReflectionPad2d(padding),
            nn.Conv2d(C_in, C_out, kernel_size, stride=stride, bias=False),
            nn.BatchNorm2d(C_out, affine=affine),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.op(x)


class ReLUConv(nn.Module):
    def __init__(self, C_in, C_out, kernel_size, stride, padding):
        super(ReLUConv, self).__init__()
        self.op = nn.Sequential(
            nn.ReflectionPad2d(padding),
            nn.Conv2d(C_in, C_out, kernel_size, stride=stride, padding=0, bias=False),
            nn.ReLU(inplace=True))

    def forward(self, x):
        return self.op(x)


class DilConv(nn.Module):
    def __init__(self, C_in, C_out, kernel_size, stride, padding, dilation, affine=True):
        super(DilConv, self).__init__()
        self.op = nn.Sequential(
            nn.ReflectionPad2d(padding),
            nn.Conv2d(C_in, C_in, kernel_size=kernel_size, stride=stride, padding=0, dilation=dilation, groups=C_in, bias=False),
            nn.BatchNorm2d(C_in, affine=affine),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(padding),
            nn.Conv2d(C_in, C_out, kernel_size=kernel_size, stride=stride, padding=0, dilation=dilation, groups=C_in, bias=False),
            nn.BatchNorm2d(C_in, affine=affine),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.op(x)


class ResBlock(nn.Module):
    def __init__(self, C_in, C_out, kernel_size, stride, padding, affine=True):
        super(ResBlock, self).__init__()
        self.main = nn.Sequential(
            nn.ReflectionPad2d(padding),
            nn.Conv2d(C_in, C_in, kernel_size=kernel_size, stride=stride, groups=C_in, bias=False),
            nn.BatchNorm2d(C_in, affine=affine),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(padding),
            nn.Conv2d(C_in, C_out, kernel_size=kernel_size, stride=stride, groups=C_in, bias=False),
            nn.BatchNorm2d(C_out, affine=affine)
        )

    def forward(self, x):
        return x + self.main(x)


class SepConv(nn.Module):
    def __init__(self, C_in, C_out, kernel_size, stride, padding, affine=True):
        super(SepConv, self).__init__()
        self.op = nn.Sequential(
            nn.ReflectionPad2d(padding),
            nn.Conv2d(C_in, C_out, kernel_size=kernel_size, stride=stride, padding=0, groups=C_in, bias=False),
            nn.BatchNorm2d(C_out, affine=affine),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(padding),
            nn.Conv2d(C_in, C_out, kernel_size=kernel_size, stride=stride, padding=0, groups=C_in, bias=False),
            nn.BatchNorm2d(C_out, affine=affine),
            nn.ReLU(inplace=True),)

    def forward(self, x):
        return self.op(x)