# -*-coding:utf-8-*-
import torch
from utils import tools
from utils.tools import Logger, Timer
from utils import constance
from utils.ssm_psnr_utils import getPSNR, getSSIM
from utils.objective import GANLoss, MSELoss, L1Loss, TVLoss, ChannelMsePenalty,AngularLoss
#from nets.pix2pix import Decoder
#from nets.tiny_unet_2 import Discriminator, Decorder
from nets.tiny_unet_3 import Discriminator, Decorder
from torchvision.utils import save_image
import os
import time
import datetime
import matplotlib.pyplot as plt


class Model(object):
    def __init__(self, data_loader, val_loader, config):
        self.train_loader = data_loader
        self.val_loader = val_loader
        self.mode = config.mode
        self.global_g_dim = config.global_G_ngf
        self.global_d_dim = config.global_D_ndf

        self.global_glr = config.global_glr
        self.global_dlr = config.global_dlr

        self.beta1 = config.beta1
        self.beta2 = config.beta2
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.crop_size = config.crop_size
        self.image_size = config.image_size
        self.batch_size = config.batch_size

        self.resume_epoch = config.resume_epoch
        self.num_epoch = config.num_epoch
        self.num_recurrent = config.num_recurrent

        self.log_step = config.log_step
        self.log_dir = config.log_dir
        self.use_tensorboard = config.use_tensorboard
        self.sample_step = config.sample_step

        self.sample_dir = config.sample_dir
        self.model_save_dir = config.model_save_dir
        self.lr_update_step = config.lr_update_step
        self.num_epoch_decay = config.num_epoch_decay
        self.result_dir = config.result_dir
        self.test_epoch = config.test_epoch
        self.build_tensorboard() if self.use_tensorboard else None
        self.lambda_global_gan = config.lambda_global_gan
        self.lambda_global_l1 = config.lambda_global_l1
        self.lambda_tv = config.lambda_tv
        self.lambda_angular = config.lambda_angular

        if self.mode.lower() == constance.TRAIN:
            self.gan_loss = GANLoss().to(self.device)
            self.global_l1_loss = MSELoss().to(self.device)
            # self.channelMse_loss = ChannelMsePenalty().to(self.device)
            self.angular_loss = AngularLoss().to(self.device)
            # self.tv_loss = TVLoss().to(self.device)
        self.build_model()

    def restore_model(self, resume_epoch):
        """Restore the trained generator and discriminator."""
        print('Loading the trained models from step {}...'.format(resume_epoch))
        global_G_path = os.path.join(self.model_save_dir, '{}-global_G.ckpt'.format(resume_epoch))
        self.global_G.load_state_dict(torch.load(global_G_path, map_location=lambda storage, loc: storage))

        if self.mode.lower() == constance.TRAIN:
            for i in range(self.num_recurrent):
                self.__getattribute__("D_" + str(i + 1)).load_state_dict(
                    torch.load(os.path.join(self.model_save_dir, ("{}-D_" + str(i + 1) + ".ckpt").format(resume_epoch)),
                               map_location=lambda storage, loc: storage))

            print("Updating the params for {} model's optimizer ...".format(resume_epoch))
            if resume_epoch >= self.num_epoch_decay:
                global_glr = self.global_glr / (2 ** ((resume_epoch - self.num_epoch_decay) // self.lr_update_step + 1))
                global_dlr = self.global_dlr / (2 ** ((resume_epoch - self.num_epoch_decay) // self.lr_update_step + 1))
                self.update_lr(global_glr, global_dlr)
                print('Decayed learning rates, global_glr: {}. global_dlr: {}. '
                      .format(global_glr, global_dlr))

    def build_tensorboard(self):
        """Build a tensorboard logger."""
        self.logger = Logger(self.log_dir)

    def build_model(self):
        """create a generator and a discriminators"""
        self.global_G = Decoder(self.global_g_dim)
        #self.global_G = Generator(self.global_g_dim)
        self.global_g_optimizer = torch.optim.Adam(self.global_G.parameters(), self.global_glr, [self.beta1, self.beta2])
        self.print_network(self.global_G, 'global_G')
        self.global_G.to(self.device)

        if self.mode.lower() == constance.TRAIN:
            for i in range(self.num_recurrent):
                self.__setattr__("D_" + str(i + 1),
                                 Discriminator(self.global_d_dim))
                self.__setattr__("d" + str(i + 1) + "_optimizer",
                torch.optim.Adam(self.__getattribute__("D_" + str(i + 1)).parameters(),
                                 self.global_dlr, [self.beta1, self.beta2]))
                self.print_network(self.__getattribute__("D_" + str(i + 1)), "D_" + str(i + 1))
                self.__getattribute__("D_" + str(i + 1)).to(self.device)

    def reset_grad(self):
        """Reset the gradient buffers."""
        self.global_g_optimizer.zero_grad()
        for i in range(self.num_recurrent):
            self.__getattribute__("d" + str(i+1) + "_optimizer").zero_grad()

    def print_network(self, model, name):
        """print the information of networks"""
        num_params = 0
        for p in model.parameters():
            num_params += p.numel()
        print(model)
        print(name)
        print("The number of parameters: {}".format(num_params))

    def update_lr(self, global_glr, global_dlr):
        """Decay learning rates of the generator and discriminator."""
        for param_group in self.global_g_optimizer.param_groups:
            param_group['lr'] = global_glr

        for i in range(self.num_recurrent):
            for param_group in self.__getattribute__("d" + str(i+1) + "_optimizer").param_groups:
                param_group['lr'] = global_dlr

    def denorm(self, x):
        """Convert the range from [-1, 1] to [0, 1]."""
        out = (x + 1) / 2
        return out.clamp_(0, 1)

    def preprocess(self, combine_image_batch):
        """preprocess data"""
        distored = combine_image_batch[:, :, :, :self.crop_size]
        clean = combine_image_batch[:, :, :, self.crop_size:]
        return distored, clean

    def train(self):
        """train model"""
        data_loader = self.train_loader
        start_epoch = 0
        if self.resume_epoch:
            start_epoch = self.resume_epoch
            self.restore_model(self.resume_epoch)

        # Start training.
        print('Start training...')
        start_time = time.time()
        for epoch in range(start_epoch, self.num_epoch):
            global_loss = {}
            for bz_iter, tensor_dic in enumerate(data_loader):
                muddy, clean = tensor_dic["muddy"], tensor_dic["clean"]
                distored_real = muddy.to(self.device)
                clean_real = clean.to(self.device)
                if 0 == bz_iter:
                    result_list = [distored_real]
                    for k in range(self.num_recurrent):
                        self.reset_grad()
                        clean_fake = self.global_G(distored_real)
                        result_list.append(clean_fake)
                        distored_step2 = clean_fake.detach()

                        real_dc = torch.cat((distored_real, clean_real), dim=1)
                        fake_dc = torch.cat((distored_real, clean_fake), dim=1)

                        global_d_out_real = self.__getattribute__("D_" + str(k + 1))(real_dc)
                        global_d_loss_real = self.lambda_global_gan * self.gan_loss(global_d_out_real, True)
                        global_d_out_fake = self.__getattribute__("D_" + str(k + 1))(fake_dc.detach())
                        global_d_loss_fake = self.lambda_global_gan * self.gan_loss(global_d_out_fake, False)
                        global_d_loss = (global_d_loss_real + global_d_loss_fake) * 0.5
                        global_d_loss.backward()
                        self.__getattribute__("d" + str(k + 1) + "_optimizer").step()
                        global_loss["Cycle" + str(k + 1) + "/d_loss"] = global_d_loss.item()
                        # =================================================================================== #
                        #                             2. Train the  Generater                                 #
                        # =================================================================================== #
                        self.reset_grad()
                        global_g_out = self.__getattribute__("D_" + str(k + 1))(fake_dc)
                        global_g_loss_gan = self.lambda_global_gan * self.gan_loss(global_g_out, True) * 0.5
                        global_loss_l1 = self.lambda_global_l1 * self.global_l1_loss(clean_real, clean_fake)
                        angular_loss = self.lambda_angular * self.angular_loss(clean_real, clean_fake)
                        g_loss = global_g_loss_gan + global_loss_l1 + angular_loss
                        g_loss.backward()
                        self.global_g_optimizer.step()
                        global_loss["Cycle" + str(k + 1) + "/g_loss"] = global_g_loss_gan.item()
                        global_loss["Cycle" + str(k + 1) + "/ang_loss"] = angular_loss.item()
                        global_loss["Cycle" + str(k + 1) + "/mse_loss"] = global_loss_l1.item()
                        distored_real = distored_step2
                    result_list.append(clean_real)
                    result_concat = torch.cat(result_list, dim=3)
                    sample_path = os.path.join(self.sample_dir, '{}-epoch-images.jpg'.format(epoch))
                    save_image((self.denorm(result_concat.data.cpu())), sample_path, nrow=2, padding=0)
                    print('Saved real and fake images into {}...'.format(sample_path))

                else:
                    # =================================================================================== #
                    #                             2. Train the  Discriminator                             #
                    # =================================================================================== #
                    for k in range(self.num_recurrent):
                        self.reset_grad()
                        clean_fake = self.global_G(distored_real)
                        distored_step2 = clean_fake.detach()

                        real_dc = torch.cat((distored_real, clean_real), dim=1)
                        fake_dc = torch.cat((distored_real, clean_fake), dim=1)

                        global_d_out_real = self.__getattribute__("D_" + str(k + 1))(real_dc)
                        global_d_loss_real = self.lambda_global_gan * self.gan_loss(global_d_out_real, True)
                        global_d_out_fake = self.__getattribute__("D_" + str(k + 1))(fake_dc.detach())
                        global_d_loss_fake = self.lambda_global_gan * self.gan_loss(global_d_out_fake, False)
                        global_d_loss = (global_d_loss_real + global_d_loss_fake) * 0.5
                        global_d_loss.backward()
                        self.__getattribute__("d" + str(k + 1) + "_optimizer").step()
                        global_loss["Cycle" + str(k + 1) + "/d_loss"] = global_d_loss.item()
                        # =================================================================================== #
                        #                             2. Train the  Generater                                 #
                        # =================================================================================== #
                        self.reset_grad()
                        global_g_out = self.__getattribute__("D_" + str(k + 1))(fake_dc)
                        global_g_loss_gan = self.lambda_global_gan * self.gan_loss(global_g_out, True) * 0.5
                        global_loss_l1 = self.lambda_global_l1 * self.global_l1_loss(clean_real, clean_fake)
                        angular_loss = self.lambda_angular * self.angular_loss(clean_real, clean_fake)
                        g_loss = global_g_loss_gan + global_loss_l1 + angular_loss
                        g_loss.backward()
                        self.global_g_optimizer.step()
                        global_loss["Cycle" + str(k + 1) + "/g_loss"] = global_g_loss_gan.item()
                        global_loss["Cycle" + str(k + 1) + "/ang_loss"] = angular_loss.item()
                        global_loss["Cycle" + str(k + 1) + "/mse_loss"] = global_loss_l1.item()

                        distored_real = distored_step2

                    # =================================================================================== #
                    #                                 4. Miscellaneous                                    #
                    # =================================================================================== #

                    if (bz_iter + 1) % self.log_step == 0:
                        et = time.time() - start_time
                        et = str(datetime.timedelta(seconds=et))[:-7]
                        global_str = ""
                        for tag, value in global_loss.items():
                            global_str += "{}: {:.6f}     ".format(tag, value)
                        print("Elapsed [{}], Epoch [{}/{}], Iteration [{}/{}]:"
                              .format(et, epoch+1, self.num_epoch, bz_iter + 1, len(self.train_loader)))
                        print(global_str)

                        if self.use_tensorboard:
                            for tag, value in global_loss.items():
                                self.logger.scalar_summary(tag, value, len(self.train_loader) * epoch + bz_iter + 1)

            # with torch.no_grad():
            #     distored_fixed = muddy.to(self.device)
            #     clean_fixed = clean.to(self.device)
            #     clean_fake1 = self.global_G(distored_fixed)
            #     result_list = [distored_fixed, clean_fake1, clean_fixed]
            #     result_concat = torch.cat(result_list, dim=3)
            #     sample_path = os.path.join(self.sample_dir, '{}-epoch-images.jpg'.format(epoch))
            #     save_image((self.denorm(result_concat.data.cpu())), sample_path, nrow=2, padding=0)
            #     print('Saved real and fake images into {}...'.format(sample_path))

            global_G_path = os.path.join(self.model_save_dir, '{}-global_G.ckpt'.format(epoch + 1))
            torch.save(self.global_G.state_dict(), global_G_path)
            for k in range(self.num_recurrent):
                torch.save(self.__getattribute__("D_" + str(k + 1)).state_dict(),
                           os.path.join(self.model_save_dir, ("{}-D_" + str(k + 1) + ".ckpt").format(epoch + 1)))
            print('Saved model checkpoints into {}...'.format(self.model_save_dir))

            if (epoch + 1) >= self.num_epoch_decay and (epoch + 1) % self.lr_update_step == 0:
                global_glr = self.global_glr / (2 ** ((epoch + 1 - self.num_epoch_decay) // self.lr_update_step) + 1)
                global_dlr = self.global_dlr / (2 ** ((epoch + 1 - self.num_epoch_decay) // self.lr_update_step) + 1)
                self.update_lr(global_glr, global_dlr)
                print('Decayed learning rates, global_glr: {}. global_dlr: {}.'
                      .format(global_glr, global_dlr))
