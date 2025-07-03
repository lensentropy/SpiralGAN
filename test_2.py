import torch
from torchvision.utils import save_image
import os
from nets.tiny_unet_2 import Decoder
import argparse
from torch.backends import cudnn
import torch.nn as nn
from torchvision import transforms as T
from torchvision.datasets import ImageFolder
from torch.utils import data
# from skimage.measure import compare_psnr as ski_psnr
# from skimage.measure import compare_ssim as ski_ssim
# from skimage.measure import compare_mse as ski_mse

"""
the dir of testing image:
root:
    path1:
         :image_1.png
         :image_2.png
         :image_3.png
              .
              .
              .
    path2:
         :image_1.jpg
         :image_2.jpg
              .
              .
              .
            
the width and height of testing image must be divisible by 256
"""


class Loader(nn.Module):
    def __init__(self, image_dir, batch_size=1, num_workers=4):
        super(Loader, self).__init__()
        self.image_dir = image_dir
        self.batch_size = batch_size
        self.num_workers = num_workers

    def forward(self):
        """Build and return a data loader."""
        transform = list()
        # transform.append(T.Resize([768, 512]))  ## height  width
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

    def restore_model(self, generator_path):
        """Restore the trained generator and discriminator."""
        print('Loading the trained models from step {}...'.format(generator_path))
        self.generator.load_state_dict(torch.load(generator_path, map_location=lambda storage, loc: storage))

    def build_model(self):
        """create a generator and a discriminators"""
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

    def test(self):
        # Load the trained generator.
        self.restore_model(config.model_save_dir)
        data_loader = self.data_loader

        if not os.path.exists(config.result_dir):
            os.makedirs(config.result_dir)

        with torch.no_grad():
            for i, (val_img, _) in enumerate(data_loader):
                x_real_name = data_loader.batch_sampler.sampler.data_source.imgs[i][0]
                basename = os.path.basename(x_real_name)
                print(i + 1, basename)
                temp_list = []
                distored_val = val_img.to(self.device)
                # temp_list.append(distored_val)
                result_path = os.path.join(config.result_dir, basename)
                clean_fake = self.generator(distored_val)
                temp_list.append(clean_fake)
                clean_fake1 = torch.cat(temp_list, dim=3)
                save_image((self.denorm(clean_fake1.data.cpu())),
                           result_path, nrow=1, padding=0)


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
    parser.add_argument('--global_G_ngf', type=int, default=32)
    parser.add_argument('--num_recurrent', type=int, default=8)
    parser.add_argument('--data_dir', type=str,
                        default='/data/tip_coral/sub-sample')
    parser.add_argument('--model_save_dir', type=str,
                        default='./model/80-global_G.ckpt')
    parser.add_argument('--result_dir', type=str,
                        default='/data/tip_coral/enhanced')
    torch.cuda.set_device(0)

    config = parser.parse_args()
    print(config)
    main(config)


