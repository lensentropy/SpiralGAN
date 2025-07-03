import torch
from torchvision.utils import save_image
import os
#from nets.oattention1 import Generator
#from nets.pix2pix import Decoder
from nets.tiny_unet_2 import Decoder
#from nets.import Generator
from utils.tools import Logger, Timer
import argparse
from torch.backends import cudnn
import torch.nn as nn
from torchvision import transforms as T
from torchvision.datasets import ImageFolder
from torch.utils import data
from utils.uqim_utils import getUIQM
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from skimage.measure import compare_psnr as ski_psnr
from skimage.measure import compare_ssim as ski_ssim
from skimage.measure import compare_mse as ski_mse


class Loader(nn.Module):
    def __init__(self, image_dir, batch_size=1, num_workers=4):
        super(Loader, self).__init__()
        self.image_dir = image_dir
        self.batch_size = batch_size
        self.num_workers = num_workers

    def forward(self):
        """Build and return a data loader."""
        transform = list()
        # transform.append(T.Resize([512, 512]))
        transform.append(T.ToTensor())
        transform.append(T.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)))
        transform = T.Compose(transform)
        dataset = ImageFolder(self.image_dir, transform)
        data_loader = data.DataLoader(dataset=dataset,
                                      batch_size=self.batch_size,
                                      num_workers=self.num_workers)
        return data_loader


class Solver(object):
    def __init__(self, data_loader, config):
        self.data_loader = data_loader
        self.global_g_dim = config.global_G_ngf
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_save_dir = config.model_save_dir
        self.result_dir = config.result_dir
        self.build_model()

        self.ski_psnr = ski_psnr
        self.ski_ssim = ski_ssim
        self.ski_mse = ski_mse

    def restore_model(self, resume_epoch):
        """Restore the trained generator and discriminator."""
        print('Loading the trained models from step {}...'.format(resume_epoch))
        generator_path = os.path.join(self.model_save_dir, '{}-global_G.ckpt'.format(resume_epoch))
        self.generator.load_state_dict(torch.load(generator_path, map_location=lambda storage, loc: storage))

    def build_model(self):
        """create a generator and a discrimin"""
        self.generator = Decoder(self.global_g_dim)
        self.print_network(self.generator, 'G')
        self.generator.to(self.device)
        

    def print_network(self, model, name):
        """print the information of networks"""
        num_params = 0
        for p in model.parameters():
            num_params += p.numel()
        print(model)
        print(name)
        print("The number of parameters: {}".format(num_params))

    def denorm(self, x):
        """Convert the range from [-1, 1] to [0, 1]."""
        out = (x + 1) / 2
        return out.clamp_(0, 1)

    def preprocess2(self, combine_image_batch):
        """preprocess data"""
        distored = combine_image_batch[:, :, :, :256]
        clean = combine_image_batch[:, :, :, 256:]
        return distored, clean

    def compute_PSNR_SSIM(self, target, generate):
        target = self.denorm(target).mul(255).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
        generate = self.denorm(generate).mul(255).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
        ski_ssim = self.ski_ssim(generate, target, multichannel=True)
        ski_psnr = self.ski_psnr(generate, target)
        ski_mse = self.ski_mse(generate, target)

        return [ski_ssim, ski_psnr, ski_mse]

    def test(self):
        # Load the trained generator.
        plot_list_x = []
        plot_list_ssim = []
        plot_list_spnr = []
        plot_list_mse = []
        plot_list_uiqm = []
        begin_epoch = 80
        end_epoch = 90

        step = 10
        for k in range(begin_epoch, end_epoch, step):
            plot_list_x.append(k)
            self.restore_model(k)
            data_loader = self.data_loader
            _t = {'im_detect': Timer()}
            with torch.no_grad():
                value_loss = {}
                # for i, (distored_real, _) in enumerate(data_loader):
                #     _t["im_detect"].tic()
                #     x_real_name = data_loader.batch_sampler.sampler.data_source.imgs[i][0]
                #     basename = os.path.basename(x_real_name)
                #     # print(basename)
                #     result_path = os.path.join(self.result_dir, str(k))
                #
                #     if not os.path.exists(result_path):
                #         os.makedirs(result_path)
                #
                #     result_path = os.path.join(result_path, basename)
                #     distored_real = distored_real.to(self.device)
                #     clean_fake1 = self.global_G(distored_real)
                #     save_image((self.denorm(clean_fake1.data.cpu())), result_path, nrow=1, padding=0)
                #
                #     _t["im_detect"].toc()
                #     print('{}  {:.3f}s'.format(x_real_name, _t["im_detect"].diff))

                ssim, psnr, mse = 0., 0., 0.
                uiqm = 0.
                for i, (val_img, _) in enumerate(data_loader):
                    x_real_name = data_loader.batch_sampler.sampler.data_source.imgs[i][0]
                    basename = os.path.basename(x_real_name)
                    print(i+1, basename)
                    temp_list = []
                    result_path = os.path.join(self.result_dir, str(k))
                    if not os.path.exists(result_path):
                        os.makedirs(result_path)
                    #result_path1 = os.path.join(result_path, "dis_"+basename)
                    #save_image(self.denorm(val_img), result_path1, nrow=1,padding=0)
                    # distored_val, clean_val = self.preprocess2(val_img)
                    # temp_list.append(distored_val)
                    result_path2 = os.path.join(result_path, "fake_"+basename)
                    distored_val = val_img.to(self.device)
                    #distored_val = torch.cat([distored_val, distored_val], dim=1)
                    clean_fake1 = self.generator(distored_val)
                    clean_fake1 = clean_fake1.data.cpu()
                    save_image((self.denorm(clean_fake1)), result_path2, nrow=1, padding=0)

                    clean_fake1 = self.denorm(torch.squeeze(clean_fake1)).mul(255). \
                        clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
                    value = getUIQM(clean_fake1)
                    uiqm += value
                plot_list_uiqm.append(uiqm / len(data_loader))

        #             clean_val = torch.squeeze(clean_val)
        #             clean_fake1 = torch.squeeze(clean_fake1.data.cpu())
        #             value = self.compute_PSNR_SSIM(clean_val, clean_fake1)
        #             ssim += value[0]
        #             psnr += value[1]
        #             mse += value[2]
        #
        #         plot_list_ssim.append(ssim / len(data_loader))
        #         plot_list_spnr.append(psnr / len(data_loader))
        #         plot_list_mse.append(mse / len(data_loader))
        #
        # plt.title('SSIM Result Analysis')
        # plt.plot(plot_list_x, plot_list_ssim, color='green', label='SSIM')
        # for a, b in zip(plot_list_x, plot_list_ssim):
        #     plt.text(a, b, '%.4f' % b, ha='center', va='bottom', fontsize=10)
        # plt.legend()  # 显示图例
        # plt.xlabel('epoch times')
        # plt.ylabel('value')
        # plt.savefig(os.path.join(self.result_dir, str(begin_epoch) + "_"
        #                          + str(end_epoch-10) + "_" + str(step) + "SSIM-results.png"))
        # plt.close()
        #
        # plt.title('PSNR Result Analysis')
        # plt.plot(plot_list_x, plot_list_spnr, color='red', label='PSNR')
        # for a, b in zip(plot_list_x, plot_list_spnr):
        #     plt.text(a, b, '%.4f' % b, ha='center', va='bottom', fontsize=10)
        # plt.legend()  # 显示图例
        # plt.xlabel('epoch times')
        # plt.ylabel('value')
        # plt.savefig(os.path.join(self.result_dir, str(begin_epoch) + "_"
        #                          + str(end_epoch-10) + "_" + str(step) + "PSNR-results.png"))
        # plt.close()
        #
        # plt.title('MSE Result Analysis')
        # plt.plot(plot_list_x, plot_list_mse, color='blue', label='MSE')
        # for a, b in zip(plot_list_x, plot_list_mse):
        #     plt.text(a, b, '%.4f' % b, ha='center', va='bottom', fontsize=10)
        # plt.legend()  # 显示图例
        # plt.xlabel('epoch times')
        # plt.ylabel('value')
        # plt.savefig(os.path.join(self.result_dir, str(begin_epoch) + "_"
        #                          + str(end_epoch-10) + "_" + str(step) + "MSE-results.png"))
        # plt.close()
        plt.title('UIQM Result Analysis')
        plt.plot(plot_list_x, plot_list_uiqm, color='green', label='UIQM')
        # for a, b in zip(plot_list_x, plot_list_ssim):
        #     plt.text(a, b, '%.4f' % b, ha='center', va='bottom', fontsize=10)
        plt.legend()  # 显示图例
        plt.xlabel('epoch times')
        plt.ylabel('value')
        plt.savefig(os.path.join(self.result_dir, str(begin_epoch) + "_"
                                 + str(end_epoch - 10) + "_" + str(step) + "UIQM-results.png"))
        plt.close()


def main(config):
    # For fast training.
    cudnn.benchmark = True

    # Create directories if not exist.
    data_loader = Loader(config.data_dir)
    solver = Solver(data_loader(), config)
    solver.test()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # net
    parser.add_argument('--global_G_ngf', type=int, default=32, help='number of conv filters in the first layer of G')
    parser.add_argument('--num_workers', type=int, default=4)
    # parser.add_argument('--data_dir', type=str, default='/media/hry/udata/candelete_test/2/data/val/', help="data folder")
    parser.add_argument('--data_dir', type=str,
                        # default='/media/hry/2T/underwater_restoration/Super_Restoration/Operation-wise-attention-network/dataset/mydata_test/4/')
                        # default='/media/hry/B501_Hry/0experimence_data/data/LiCongYing/combine/test/')
                        # default='/media/hry/2T/underwater_restoration/restoration_v5/data/test/1/')
                        # default='/media/hry/2T/underwater_restoration/restoration_v5/data/test/7681240/')
                        default='/media/hry/D0621AA7621A91F8/2/ori_img/1/')
                        # default='/media/hry/udata/candelete_test/1/')
    # default='/media/hry/B501_Hry/0experimence_data/data/SeaThru/SEATHRU3/')
    # default='/media/hry/B501_Hry/0experimence_data/data/ZXL_POOL/')
    # default='/media/hry/B501_Hry/0experimence_data/data/FIUN_GAN_768512/')
    # default='/media/hry/MyMobileHD/0comparedata/EUVP/')
    # default='/media/hry/B501_Hry/0experimence_data/data/Remove/')
    # default='/media/hry/MyMobileHD/0comparedata/URPC/')`
    # default='/media/hry/B501_Hry/0experimence_data/data/URPC/real_water_URPC2019/image/img/img/')
    # default='/media/hry/B501_Hry/0experimence_data/data/URPC/real_water_URPC2019/image/img/img/')
    # default='/media/hry/B501_Hry/0experimence_data/data/RAW/image/')
    # default='/media/hry/MyMobileHD/0comparedata/Paired_Img/muddy_fake/')
    # default='/media/hry/MyMobileHD/0comparedata/UGAN_512/')
    # default='/media/hry/MyMobileHD/0comparedata/UIEB/raw/TOTAL/')
    # default='/media/hry/2T/underwater_restoration/Super_Restoration/pytorch-CycleGAN-and-pix2pix/results/water_cycle/test_latest/')
    parser.add_argument('--model_save_dir', type=str,
                       default='/media/hry/D0621AA7621A91F8/MResearch/ECCV/model/')
    parser.add_argument('--result_dir', type=str,
                        default='/media/hry/D0621AA7621A91F8/2/ours/')
    # parser.add_argument('--result_dir', type=str,
    # default='/media/hry/B501_Hry/consequence/L1_HalfD_noDailC/9_8RNN_100L2_1GAN64_0TV_0AG_2ALayer_200epoch_Noise/150/Seathru/image/')
    # default='/media/hry/MyMobileHD/0experience/L1_HalfD_noDailC/11_8RNN_100L2_1GAN64_0TV_001AG_2ALayer_200epoch_Noise/200/URPC/image')

    torch.cuda.set_device(0)

    config = parser.parse_args()
    print(config)
    main(config)

