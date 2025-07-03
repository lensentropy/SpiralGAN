# -*-coding:utf-8-*-
import os
import argparse
import torch

parser = argparse.ArgumentParser()


config = parser.parse_args()


class Options(object):
    def __init__(self):
        self.parser = argparse.ArgumentParser()

    def param_setting(self):
        self.parser.add_argument('--global_G_ngf', type=int, default=32,
                                 help='number of conv filters in the first layer of G')
        self.parser.add_argument('--global_D_ndf', type=int, default=64,
                                 help='number of conv filters in the first layer of MBD')
        self.parser.add_argument('--num_branch', type=int, default=1,
                                 help='number of branch in each MBDiscriminator')
        self.parser.add_argument('--num_recurrent', type=int, default=4,
                                 help='number of recurrent')

        self.parser.add_argument('--gpu_id', type=int, default=0,
                                 help='gpu ids: e.g.0,1,2 use -1 for CPU')
        # train
        self.parser.add_argument('--image_size', type=int, default=256,
                                 help='image resolution')
        self.parser.add_argument('--crop_size', type=int, default=256,
                                 help='crop size for the RaFD dataset')
        self.parser.add_argument('--batch_size', type=int, default=32,
                                 help='mini-batch size')

        self.parser.add_argument('--num_epoch', type=int, default=200,
                                 help='number of total iterations for training net')
        self.parser.add_argument('--num_epoch_decay', type=int, default=80,
                                 help='number of iterations for decaying lr')

        self.parser.add_argument("--global_glr", type=float, default=0.0001,
                                 help="initial learning rate for adam")
        self.parser.add_argument("--global_dlr", type=float, default=0.0001,
                                 help="initial learning rate for adam")
        self.parser.add_argument('--beta1', type=float, default=0.5,
                                 help='beta1 for Adam optimizer')
        self.parser.add_argument('--beta2', type=float, default=0.999,
                                 help='beta2 for Adam optimizer')
        self.parser.add_argument('--lambda_global_l1', type=float, default=100,
                                 help='beta2 for Adam optimizer')
        self.parser.add_argument('--lambda_global_gan', type=float, default=1,
                                 help='beta2 for Adam optimizer')
        self.parser.add_argument('--lambda_tv', type=float, default=1,
                                 help='beta2 for Adam optimizer')
        self.parser.add_argument('--lambda_angular', type=float, default=0.1,
                                 help='beta2 for Adam optimizer')
        self.parser.add_argument('--num_workers', type=int, default=4)
        self.parser.add_argument('--use_tensorboard', type=self.str2bool, default=True,
                                 help='record or not')


        # Step size.
        self.parser.add_argument('--log_step', type=int, default=1)
        self.parser.add_argument('--sample_step', type=int, default=100)
        self.parser.add_argument('--lr_update_step', type=int, default=50)

        self.parser.add_argument('--mode', type=str, default='train', choices=['train', 'test'])

        self.parser.add_argument('--data_dir', type=str, default='/data/detection/HICRD_paired/train',
                                 help="data folder")
        self.parser.add_argument('--val_dir', type=str, default='/data/detection/HICRD_paired/val/',
                                 help="data folder")

        self.parser.add_argument('--out_dir', type=str,
                                 default='exp/',
                                 help="data folder")
        self.parser.add_argument('--resume_epoch', type=int, default=None,
                                 help='resume training from this step')
        self.parser.add_argument('--test_epoch', type=int, default=100,
                                 help='test model from this step')

        self.parser.add_argument('--log_dir', type=str,
                                 default=os.path.join(self.parser.get_default("out_dir"), 'logs'))
        self.parser.add_argument('--model_save_dir', type=str,
                                 default=os.path.join(self.parser.get_default("out_dir"), 'models'))
        self.parser.add_argument('--sample_dir', type=str,
                                 default=os.path.join(self.parser.get_default("out_dir"), 'samples'))
        self.parser.add_argument('--result_dir', type=str,
                                 default=os.path.join(self.parser.get_default("out_dir"), 'results'))

        config = self.parser.parse_args()
        self.param_init(config)
        print(config)
        return config

    def str2bool(self, v):
        return v.lower() in ('true')

    def param_init(self, config):
        # Create directories if not exist.
        if not os.path.exists(config.log_dir):
            os.makedirs(config.log_dir)
        if not os.path.exists(config.model_save_dir):
            os.makedirs(config.model_save_dir)
        if not os.path.exists(config.sample_dir):
            os.makedirs(config.sample_dir)
        if not os.path.exists(config.result_dir):
            os.makedirs(config.result_dir)

        if config.mode == "test":
            config.batch_size = 1

        gpu_id = int(config.gpu_id)
        torch.cuda.set_device(gpu_id)


if __name__ == '__main__':
    config = Options().param_setting()
