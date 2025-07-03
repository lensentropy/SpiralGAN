# -*- coding:utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from math import exp
import numpy as np
from math import pi

def create_laplacian_window(window_size=3, channel=3):
    #lp = torch.Tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
    lp = torch.Tensor([[1, 1, 1], [1, -8, 1], [1, 1, 1]])
    _2D_window = lp.float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window


def laplacian(image, window, window_size=3):
    padd = 0
    (_, channel, height, width) = image.size()
    if window is None:
        real_size = min(window_size, height, width)
        window = create_laplacian_window(real_size, channel).to(image.device)

    mu1 = F.conv2d(image, window, padding=padd, groups=channel)
    return mu1


class Laplacian1(nn.Module):
    def __init__(self, window_size=3, channel=3):
        super(Laplacian1, self).__init__()
        self.window_size = window_size
        self.channel = channel
        self.window = create_laplacian_window(window_size, channel)

    def forward(self, image):
        (_, channel, _, _) = image.size()

        if channel == self.channel and self.window.dtype == image.dtype:
            window = self.window
        else:
            window = create_laplacian_window(self.window_size, channel).to(image.device).type(image.dtype)
            self.window = window
            self.channel = channel

        return laplacian(image, window)


def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
    return gauss/gauss.sum()


def create_window(window_size, channel=3):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    # print(_2D_window)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    # print(window)
    return window


def ssim(img1, img2, window_size=11,
         window=None, size_average=True,
         full=False, val_range=None):
    # Value range can be different from 255.
    # Other common ranges are 1 (sigmoid) and 2 (tanh).
    if val_range is None:
        if torch.max(img1) > 128:
            max_val = 255
        else:
            max_val = 1

        if torch.min(img1) < -0.5:
            min_val = -1
        else:
            min_val = 0
        L = max_val - min_val
    else:
        L = val_range

    padd = 0
    (_, channel, height, width) = img1.size()
    if window is None:
        real_size = min(window_size, height, width)
        window = create_window(real_size, channel=channel).to(img1.device)

    mu1 = F.conv2d(img1, window, padding=padd, groups=channel)
    mu2 = F.conv2d(img2, window, padding=padd, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=padd, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=padd, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=padd, groups=channel) - mu1_mu2

    C1 = (0.01 * L) ** 2
    C2 = (0.03 * L) ** 2

    v1 = 2.0 * sigma12 + C2
    v2 = sigma1_sq + sigma2_sq + C2
    cs = torch.mean(v1 / v2)  # contrast sensitivity

    ssim_map = ((2 * mu1_mu2 + C1) * v1) / ((mu1_sq + mu2_sq + C1) * v2)

    if size_average:
        ret = ssim_map.mean()
    else:
        ret = ssim_map.mean(1).mean(1).mean(1)

    if full:
        return ret, cs
    return ret


def msssim(img1, img2, window_size=11, size_average=True, val_range=None, normalize=True):
    device = img1.device
    weights = torch.Tensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333]).to(device)
    # print(weights.size())
    levels = weights.size()[0]
    mssim = []
    mcs = []
    for _ in range(levels):
        sim, cs = ssim(img1, img2, window_size=window_size,
                       size_average=size_average, full=True, val_range=val_range)
        mssim.append(sim)
        mcs.append(cs)

        img1 = F.avg_pool2d(img1, (2, 2))
        img2 = F.avg_pool2d(img2, (2, 2))

    mssim = torch.stack(mssim)
    mcs = torch.stack(mcs)

    # Normalize (to avoid NaNs during training unstable models,
    # not compliant with original definition)
    if normalize:
        mssim = (mssim + 1) / 2
        mcs = (mcs + 1) / 2

    pow1 = mcs ** weights
    pow2 = mssim ** weights
    # From Matlab implementation https://ece.uwaterloo.ca/~z70wang/research/iwssim/
    output = torch.prod(pow1[:-1] * pow2[-1])
    return output


# Classes to re-use window
class SSIM(nn.Module):
    def __init__(self, window_size=11, size_average=True, val_range=None):
        super(SSIM, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.val_range = val_range

        # Assume 1 channel for SSIM
        self.channel = 1
        self.window = create_window(window_size)

    def forward(self, img1, img2):
        (_, channel, _, _) = img1.size()

        if channel == self.channel and self.window.dtype == img1.dtype:
            window = self.window
        else:
            window = create_window(self.window_size, channel).to(img1.device).type(img1.dtype)
            self.window = window
            self.channel = channel

        return ssim(img1, img2, window=window, window_size=self.window_size, size_average=self.size_average)


class MSSSIM(nn.Module):
    def __init__(self, window_size=11, size_average=True, channel=3):
        super(MSSSIM, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = channel

    def forward(self, img1, img2):
        # TODO: store window between calls if possible
        return msssim(img1, img2, window_size=self.window_size, size_average=self.size_average)


class TVLoss(nn.Module):
    def __init__(self):
        super(TVLoss, self).__init__()

    def forward(self, images):
        bach_size = images.size()[0]

        x_tv = images[:, :, :, 1:] - images[:, :, :, :-1]
        y_tv = images[:, :, 1:, :] - images[:, :, :-1, :]

        x_tv_size = self._tensor_size(x_tv)
        y_tv_size = self._tensor_size(y_tv)

        x_tv = torch.sum(torch.pow(x_tv, 2))
        y_tv = torch.sum(torch.pow(y_tv, 2))

        return (x_tv/x_tv_size + y_tv/y_tv_size)/bach_size

    def _tensor_size(self, inputs):
        size = inputs.size()
        return size[1] * size[2] * size[-1]


class Blur(nn.Module):
    def __init__(self):
        super(Blur, self).__init__()

    def forward(self, images, window_size=21):
        (_, c, h, w) = images.size()
        real_size = min(window_size, h, w)
        window = create_window(real_size, channel=c).to(images.device)
        window = torch.nn.Parameter(data=window, requires_grad=False)
        return F.conv2d(images, window, padding=0, stride=1, groups=c)


class L1Loss(nn.Module):
    def __init__(self):
        super(L1Loss, self).__init__()
        # torch.nn.L1Loss

    def forward(self, images, targets):
        return F.l1_loss(images, targets)
        # return torch.mean(torch.abs(images - targets))


class BalanceLoss(nn.Module):
    def __init__(self, size, balance=50, white_threshold=0.8, black_threshold=-0.8, kernel_size=16, stride=8):
        super(BalanceLoss, self).__init__()
        self.size = size
        self.balance = balance
        self.white = white_threshold
        self.black = black_threshold
        self.slip_window_size = [kernel_size, kernel_size]  # h, w
        self.stride = stride
        self.white_threshold = torch.ones(self.size[2], self.size[3]) * self.white
        self.black_threshold = torch.ones(self.size[2], self.size[3]) * self.black
        self.mask_white_global = torch.zeros(self.size)
        self.mask_black_global = torch.zeros(self.size)
        self.mask_white_local = torch.zeros(self.size)
        self.mask_black_local = torch.zeros(self.size)

    def forward(self, generate, target):
        if generate.size() != target.size() or generate.size() != self.size:
            raise Exception("size is difference between generate and target!!!!")
        size = generate.size()
        self.white_threshold = self.white_threshold.to(generate.device)
        self.black_threshold = self.black_threshold.to(generate.device)
        self.mask_white_global = torch.zeros(size).to(generate.device)
        self.mask_black_global = torch.zeros(size).to(generate.device)
        self.mask_white_local = torch.zeros(size).to(generate.device)
        self.mask_black_local = torch.zeros(size).to(generate.device)

        # L1_distance = F.l1_loss(generate, target)
        generate_mean_by_channel = torch.mean(generate, dim=1)

        light_map, _ = torch.max(generate, dim=1)
        for i in range(size[0]):
            self.mask_white_global[i, :] = torch.abs(torch.ceil(generate_mean_by_channel[i] - self.white_threshold))
            self.mask_black_global[i, :] = torch.abs(torch.ceil(self.black_threshold - generate_mean_by_channel[i]))
            #
            # self.mask_white_global[i, :] = torch.abs(torch.ceil(light_map[i] - self.white_threshold))
            # self.mask_black_global[i, :] = torch.abs(torch.ceil(self.black_threshold - light_map[i]))

        global_distance = F.l1_loss(generate * self.mask_white_global, target * self. mask_white_global) + \
                          F.l1_loss(generate * self.mask_black_global, target * self.mask_black_global)

        ax_white = self.location_white(generate)
        for i in range(generate.size(0)):
            x, y = ax_white[i, :].astype(int)
            self.mask_white_local[i, :, x:x + self.slip_window_size[0], y:self.slip_window_size[1]] = 1

        ax_black = self.location_black(generate)
        for i in range(generate.size(0)):
            x, y = ax_black[i, :].astype(int)
            self.mask_black_local[i, :, x:x + self.slip_window_size[0], y:self.slip_window_size[1]] = 1

        local_distance = F.l1_loss(generate * self.mask_white_local, target * self.mask_white_local) + \
                         F.l1_loss(generate * self.mask_black_local, target * self.mask_black_local)

        return self.balance * global_distance + self.balance * local_distance
        # return L1_distance + self.balance * global_distance + self.balance * local_distance

    def location_white(self, l2Map):
        batch_size = l2Map.size(0)
        ax_tmp = np.zeros((batch_size, 3))
        pro_height = (l2Map.size(2) - self.slip_window_size[0]) // self.stride + 1
        pro_width = (l2Map.size(3) - self.slip_window_size[1]) // self.stride + 1

        for n in range(batch_size):
            for i in range(int(pro_width)):
                for j in range(int(pro_height)):
                    _x, _y = i * self.stride, j * self.stride
                    region_score = l2Map[n, :, _x:_x + self.slip_window_size[0], _y:_y + self.slip_window_size[1]].mean()
                    if ax_tmp[n][2] < region_score.cpu().data.numpy():
                        ax_tmp[n] = _x, _y, region_score.cpu().data.numpy()

        return ax_tmp[:, :2]

    def location_black(self, l2Map):
        batch_size = l2Map.size(0)
        ax_tmp = np.zeros((batch_size, 3))
        pro_height = (l2Map.size(2) - self.slip_window_size[0]) // self.stride + 1
        pro_width = (l2Map.size(3) - self.slip_window_size[1]) // self.stride + 1

        for n in range(batch_size):
            for i in range(int(pro_width)):
                for j in range(int(pro_height)):
                    _x, _y = i * self.stride, j * self.stride
                    region_score = l2Map[n, :, _x:_x + self.slip_window_size[0], _y:_y + self.slip_window_size[1]].mean()
                    if ax_tmp[n][2] > region_score.cpu().data.numpy():
                        ax_tmp[n] = _x, _y, region_score.cpu().data.numpy()

        return ax_tmp[:, :2]


class GlobalBrightnessLoss(nn.Module):
    def __init__(self, white_threshold=0.8, black_threshold=-0.8):
        super(GlobalBrightnessLoss, self).__init__()
        self.white = white_threshold
        self.black = black_threshold

    def forward(self, generate, target):
        if generate.size() != target.size():
            raise Exception("size is difference between generate and target!!!!")

        size = generate.size()
        generate_mean_by_channel = torch.mean(generate, dim=1)
        white_threshold = (torch.ones(size[2], size[3]) * self.white).to(generate.device)
        black_threshold = (torch.ones(size[2], size[3]) * self.black).to(generate.device)
        mask_white = torch.zeros_like(generate).to(generate.device)
        mask_black = torch.zeros_like(generate).to(generate.device)
        for i in range(size[0]):
            mask_white[i, :] = torch.abs(torch.ceil(generate_mean_by_channel[i] - white_threshold))
            mask_black[i, :] = torch.abs(torch.ceil(black_threshold - generate_mean_by_channel[i]))

        white_distance = F.l1_loss(generate * mask_white, target * mask_white)
        black_distance = F.l1_loss(generate * mask_black, target * mask_black)
        return white_distance + black_distance


class ChannelPenalty(nn.Module):
    def __init__(self, r_threshold=(0.8, -0.8), g_threshold=(0.8, -0.8), b_threshold=(0.8, -0.8)):
        super(ChannelPenalty, self).__init__()
        self.R_threshold = r_threshold
        self.G_threshold = g_threshold
        self.B_threshold = b_threshold
        self.threshold = [self.R_threshold, self.G_threshold, self.B_threshold]

    def forward(self, generate, target):
        if generate.size() != target.size():
            raise Exception("size is difference between generate and target!!!!")

        mask_max = torch.zeros_like(generate).to(generate.device)
        mask_min = torch.zeros_like(generate).to(generate.device)
        size = generate.size()

        for n in range(3):
            max_threshold = (torch.ones(size[2], size[3]) * self.threshold[n][0]).to(generate.device)
            min_threshold = (torch.ones(size[2], size[3]) * self.threshold[n][1]).to(generate.device)
            generate_channel = generate[:, n: n+1]
            for i in range(size[0]):
                mask_max[i, n: n+1] = torch.abs(torch.ceil(generate_channel[i] - max_threshold))
                mask_min[i, n: n+1] = torch.abs(torch.ceil(min_threshold - generate_channel[i]))

        max_distance = F.l1_loss(generate * mask_max, target * mask_max)
        min_distance = F.l1_loss(generate * mask_min, target * mask_min)
        return max_distance + min_distance


class ChannelDistancePenalty(nn.Module):
    def __init__(self, r_distance_threshold=0.1, g_distance_threshold=0.1, b_distance_threshold=0.1):
        super(ChannelDistancePenalty, self).__init__()
        self.R_threshold = r_distance_threshold
        self.G_threshold = g_distance_threshold
        self.B_threshold = b_distance_threshold
        self.threshold = [self.R_threshold, self.G_threshold, self.B_threshold]

    def forward(self, generate, target):
        l2Map = torch.abs(generate - target)
        mask = torch.zeros_like(generate).to(generate.device)
        size = generate.size()

        for n in range(len(self.threshold)):
            threshold = (torch.ones(size[2], size[3]) * self.threshold[n]).to(generate.device)
            l2Map_channel = l2Map[:, n: n + 1]
            for i in range(size[0]):
                mask[i, n: n+1] = torch.abs(torch.ceil(l2Map_channel[i] - threshold))

        return F.l1_loss(generate * mask, target * mask)


class ChannelDistanceDispersePenalty(nn.Module):
    def __init__(self):
        super(ChannelDistanceDispersePenalty, self).__init__()

    def forward(self, generate, target):
        l1Map = torch.abs(generate - target)
        mask = torch.abs(torch.ceil(l1Map * 100)).to(generate.device)
        return torch.mean(torch.mul(l1Map, mask))


class ChannelMsePenalty(nn.Module):
    def __init__(self):
        super(ChannelMsePenalty, self).__init__()
        self.mse = torch.nn.MSELoss()

    def forward(self, generate, target):
        channel_1 = self.mse(generate[:, :1], target[:, :1])
        channel_2 = self.mse(generate[:, 1:2], target[:, 1:2])
        channel_3 = self.mse(generate[:, 2:], target[:, 2:])

        return channel_1, channel_2, channel_3


class LocalRegionLoss(nn.Module):
    def __init__(self, kernel_size=16, stride=8):
        self.slip_window_size = [kernel_size, kernel_size]  # h, w
        self.stride = stride
        super(LocalRegionLoss, self).__init__()

    def forward(self, generate, target):
        if generate.size() != target.size():
            raise Exception("size is difference between generate and target!!!!")
        # l2Map = L2Map()(generate, target)

        ## mask
        mask_white = torch.zeros_like(generate)
        ax_white = self.location_white(generate)
        for i in range(generate.size(0)):
            x, y = ax_white[i, :].astype(int)
            mask_white[i, :, y:y + self.slip_window_size[0], x:x + self.slip_window_size[1]] = 1
        white_distance = F.l1_loss(generate * mask_white, target * mask_white)

        mask_black = torch.zeros_like(generate)
        ax_black = self.location_black(generate)
        for i in range(generate.size(0)):
            x, y = ax_black[i, :].astype(int)
            mask_black[i, :, y:y + self.slip_window_size[0], x:x + self.slip_window_size[1]] = 1
        black_distance = F.l1_loss(generate * mask_black, target * mask_black)
        # short_distance = F.l1_loss(generate * torch.abs((1 - mask_white - mask_black)), target *
        #  torch.abs((1 - mask_white - mask_black)))
        return white_distance + black_distance  # + self.ws * short_distance

    def location_white(self, l2Map):
        batch_size = l2Map.size(0)
        ax_tmp = np.zeros((batch_size, 3))
        pro_height = (l2Map.size(2) - self.slip_window_size[0]) // self.stride + 1
        pro_width = (l2Map.size(3) - self.slip_window_size[1]) // self.stride + 1

        for n in range(batch_size):
            for i in range(int(pro_width)):
                for j in range(int(pro_height)):
                    _x, _y = i * self.stride, j * self.stride
                    region_score = l2Map[n, :, _y:_y + self.slip_window_size[0], _x:_x + self.slip_window_size[1]].mean()
                    if ax_tmp[n][2] < region_score.cpu().data.numpy():
                        ax_tmp[n] = _x, _y, region_score.cpu().data.numpy()

        return ax_tmp[:, :2]

    def location_black(self, l2Map):
        batch_size = l2Map.size(0)
        ax_tmp = np.zeros((batch_size, 3))
        pro_height = (l2Map.size(2) - self.slip_window_size[0]) // self.stride + 1
        pro_width = (l2Map.size(3) - self.slip_window_size[1]) // self.stride + 1

        for n in range(batch_size):
            for i in range(int(pro_width)):
                for j in range(int(pro_height)):
                    _x, _y = i * self.stride, j * self.stride
                    region_score = l2Map[n, :, _y:_y + self.slip_window_size[0], _x:_x + self.slip_window_size[1]].mean()
                    if ax_tmp[n][2] > region_score.cpu().data.numpy():
                        ax_tmp[n] = _x, _y, region_score.cpu().data.numpy()

        return ax_tmp[:, :2]


class GetPathByL2Map(nn.Module):
    def __init__(self, kernel_size=32, stride=16):
        self.slip_window_size = [kernel_size, kernel_size]  # h, w
        self.stride = stride
        super(GetPathByL2Map, self).__init__()

    def location_path(self, l2Map):
        batch_size = l2Map.size(0)
        ax_tmp = np.zeros((batch_size, 3))
        pro_height = (l2Map.size(2) - self.slip_window_size[0]) // self.stride + 1
        pro_width = (l2Map.size(3) - self.slip_window_size[1]) // self.stride + 1

        for n in range(batch_size):
            for i in range(int(pro_width)):
                for j in range(int(pro_height)):
                    _x, _y = i * self.stride, j * self.stride
                    region_score = l2Map[n, :, _y:_y + self.slip_window_size[0], _x:_x + self.slip_window_size[1]].mean()
                    if ax_tmp[n][2] < region_score.cpu().data.numpy():
                        ax_tmp[n] = _x, _y, region_score.cpu().data.numpy()

        return ax_tmp[:, :2]

    def forward(self, clean_real, clean_fake, distored):
        # l2Map = torch.pow(clean_real - clean_fake, 2)
        l2Map = torch.abs(clean_real - clean_fake)
        ax = self.location_path(l2Map)

        clean_real_list = []
        clean_fake_list = []
        distored_list = []
        for i in range(clean_real.size(0)):
            _x, _y = ax[i, :].astype(int)
            clean_real_list.append(clean_real[i, :, _y:_y + self.slip_window_size[0], _x:_x + self.slip_window_size[1]])
            clean_fake_list.append(clean_fake[i, :, _y:_y + self.slip_window_size[0], _x:_x + self.slip_window_size[1]])
            distored_list.append(distored[i, :, _y:_y + self.slip_window_size[0], _x:_x + self.slip_window_size[1]])

        clean_real_path = torch.stack(clean_real_list, dim=0)
        clean_fake_path = torch.stack(clean_fake_list, dim=0)
        distored_path = torch.stack(distored_list, dim=0)

        real_dc = torch.cat((distored_path, clean_real_path), dim=1)
        fake_dc = torch.cat((distored_path, clean_fake_path), dim=1)

        return real_dc, fake_dc, clean_real_path, clean_fake_path


class GANLoss(nn.Module):
    def __init__(self, use_lsgan=True, target_real_label=1.0, target_fake_label=0.0):
        super(GANLoss, self).__init__()
        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))
        if use_lsgan:
            self.loss = torch.nn.MSELoss()
        else:
            self.loss = torch.nn.BCELoss()

    def get_target_tensor(self, input, target_is_real):
        if target_is_real:
            target_tensor = self.real_label
        else:
            target_tensor = self.fake_label
        return target_tensor.expand_as(input)

    def __call__(self, input, target_is_real):
        target_tensor = self.get_target_tensor(input, target_is_real)
        return self.loss(input, target_tensor)


class MaxGanLoss(nn.Module):
    def __init__(self, target_real_label=1.0, target_fake_label=0.0):
        super(MaxGanLoss, self).__init__()
        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))

    def get_target_tensor(self, input, target_is_real):
        if target_is_real:
            target_tensor = self.real_label
        else:
            target_tensor = self.fake_label
        return target_tensor.expand_as(input)

    def __call__(self, input, score, target_is_real):
        target_tensor = self.get_target_tensor(input, target_is_real)
        distance = torch.pow(input - target_tensor, 2)
        y_real, _ = torch.max(distance, dim=-1)
        z_real, _ = torch.max(y_real, dim=-1)
        return torch.mean(z_real)


class BinaryCrossEntropy(nn.Module):
    def __init__(self):
        super(BinaryCrossEntropy, self).__init__()

    def forward(self, logits, target_is_real):
        """Compute binary or softmax cross entropy loss."""
        # return F.cross_entropy(logit, target)
        if target_is_real:
            target = torch.ones_like(logits)
        else:
            target = torch.zeros_like(logits)
        return F.binary_cross_entropy_with_logits(logits, target)


class MSELoss(nn.MSELoss):
    def __init__(self):
        super(MSELoss, self).__init__()

    def forward(self, inputs, targets):
        return F.mse_loss(inputs, targets)


class GradientDifference(torch.nn.Module):
    def __init__(self):
        super(GradientDifference, self).__init__()

    def forward(self, true, generated):
        """compute gradient different loss"""
        true_x_gradient = torch.abs(true[:, 1:, :, :] - true[:, :-1, :, :])
        generated_x_gradient = torch.abs(generated[:, 1:, :, :] - generated[:, :-1, :, :])
        loss_x_gradient = torch.sum(torch.pow(true_x_gradient - generated_x_gradient, 2)) * 0.5

        true_y_gradient = torch.abs(true[:, :, 1:, :] - true[:, :, :-1, :])
        generated_y_gradient = torch.abs(generated[:, :, 1:, :] - generated[:, :, :-1, :])
        loss_y_gradient = torch.sum(torch.pow(true_y_gradient - generated_y_gradient, 2)) * 0.5


        loss = loss_x_gradient + loss_y_gradient
        return loss


class AngularLoss(torch.nn.Module):

    def __init__(self):
        super(AngularLoss, self).__init__()

    def forward(self, illum_gt, illum_pred):
        # img_gt = img_input / illum_gt
        # illum_gt = img_input / img_gt
        # illum_pred = img_input / img_output

        # ACOS
        cos_between = torch.nn.CosineSimilarity(dim=1)
        cos = cos_between(illum_gt, illum_pred)
        cos = torch.clamp(cos, -0.99999, 0.99999)
        loss = torch.mean(torch.acos(cos)) * 180 / pi

        # MSE
        # loss = torch.mean((illum_gt - illum_pred)**2)

        # 1 - COS
        # loss = 1 - torch.mean(cos)

        # 1 - COS^2
        # loss = 1 - torch.mean(cos**2)
        return loss

