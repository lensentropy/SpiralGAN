# -*-coding:utf-8-*-
import os
import argparse
import torch

parser = argparse.ArgumentParser()


config = parser.parse_args()


class TestOptions(object):
    def __init__(self):
        self.parser = argparse.ArgumentParser()

    def param_setting(self):
        self.parser.add_argument('--global_G_ngf', type=int, default=32,
                                 help='number of conv filters in the first layer of G')
        self.parser.add_argument('--gpu_id', type=int, default=0,
                                 help='gpu ids: e.g.0,1,2 use -1 for CPU')
        # train
        self.parser.add_argument('--image_size', type=int, default=256,
                                 help='image resolution')
        self.parser.add_argument('--crop_size', type=int, default=256,
                                 help='crop size for the RaFD dataset')
        self.parser.add_argument('--batch_size', type=int, default=4,
                                 help='mini-batch size')

        self.parser.add_argument('--data_dir', type=str, default='data/fgan/train/',
                                 help="data folder")

        self.parser.add_argument('--out_dir', type=str,
                                 default='consequence/MultiScale/MBRTrainingStep/1_4RNN_100L2_Noise_0Ang_1TV/',
                                 help="data folder")
        self.parser.add_argument('--model_save_dir', type=str,
                                 default=os.path.join(self.parser.get_default("out_dir"), 'models'))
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
        if not os.path.exists(config.result_dir):
            os.makedirs(config.result_dir)

        gpu_id = int(config.gpu_id)
        torch.cuda.set_device(gpu_id)


if __name__ == '__main__':
    config = TestOptions().param_setting()

