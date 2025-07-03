import argparse
import os
import time
import pandas as pd
import torch
import numpy as np
import torch.optim as optim
# from cityscapesscripts.helpers.labels import trainId2label
from thop import profile, clever_format
from torch import nn
from torch.utils.data import DataLoader
from torchvision.transforms import ToPILImage
from tqdm import tqdm
os.environ["CUDA_VISIBLE_DEVICES"] = str(0)
from dataset import SUIM,suim_labels,suim_palette,suim_trainId2label
from model import FastSCNN
from PIL import Image
from utils import *

# train or val for one epoch
def train_val(task,epoch,net, data_loader, train_optimizer,classes=4,ignore_index=255):
    is_train = train_optimizer is not None
    net.train() if is_train else net.eval()
    total_loss, total_time, total_num,total_mIoU,total_mAcc,total_allAcc, data_bar = 0.0,  0.0, 0, 0.0, 0.0, 0.0, tqdm(data_loader)
    with (torch.enable_grad() if is_train else torch.no_grad()):
        for data, target, name in data_bar:
            data, target = data.cuda(), target.cuda()
            torch.cuda.synchronize()
            start_time = time.time()
            out = net(data)
            prediction = torch.argmax(out, dim=1)
            torch.cuda.synchronize()
            end_time = time.time()
            loss = loss_criterion(out, target)

            intersection, union, target = intersectionAndUnionGPU(prediction, target, classes, ignore_index)
            intersection, union, target = intersection.cpu().numpy(), union.cpu().numpy(), target.cpu().numpy()
            # accuracy = sum(intersection)/(sum(target)+ 1e-10)
            iou_class = sum(intersection) / (sum(union) + 1e-10)
            accuracy_class = sum(intersection) / (sum(target) + 1e-10)
            # print(iou_class)
            mIoU = np.mean(iou_class)
            mAcc = np.mean(accuracy_class)
            # print(mIoU)
            # print(sum(intersection))
            # allAcc = sum(intersection) / (sum(target) + 1e-10)
            if is_train:
                train_optimizer.zero_grad()
                loss.backward()
                train_optimizer.step()
            total_num += data.size(0)
            total_time += end_time - start_time
            total_loss += loss.item() * data.size(0)
            total_mIoU += mIoU*data.size(0)
            total_mAcc += mAcc*data.size(0)
            # total_allAcc += allAcc * data.size(0)

            if not is_train and epoch % save_step == 0:
                # revert train id to regular id
                for key in dut_trainId2label.keys():
                    prediction[prediction == key] = dut_trainId2label[key].id
                # save pred images
                for pred_tensor,data_tensor, pred_name in zip(prediction,data, name):
                    pred_img = ToPILImage()(pred_tensor.unsqueeze(dim=0).byte().cpu())
                    data_img=Image.open("./DUT/images/val/"+pred_name)
                    pred_img.putpalette(dut_palette)
                    weighted = Image.blend(pred_img.convert("RGBA"), data_img.convert("RGBA"), 0.5)
                    data_img.save('results/{}/epoch_{}_{}'.format(task, epoch, pred_name.replace('.jpg', '.jpg')))
                    pred_img.save('results/{}/epoch_{}_{}'.format(task, epoch, pred_name.replace('.jpg', '_color.png')))
                    weighted.save('results/{}/epoch_{}_{}'.format(task, epoch, pred_name.replace('.jpg', '_weighted.png')))

            data_bar.set_description('{} Epoch: [{}/{}] Loss: {:.4f} mIoU: {:.2f}% mAcc: {:.2f}% FPS: {:.0f}'
                                     .format('Train' if is_train else 'Val', epoch, epochs, total_loss / total_num,
                                             total_mIoU / total_num * 100,total_mAcc / total_num * 100,total_num / total_time))

    return total_loss / total_num, total_mIoU / total_num * 100, total_mAcc / total_num * 100
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Fast-SCNN')
    parser.add_argument('--data_path', default='./DUT_eng', type=str,help='Data path for cityscapes dataset')
    parser.add_argument('--task', default='DUT_eng_150', type=str, help='which task')
    parser.add_argument('--crop_h', default=512, type=int, help='Crop height for training images')
    parser.add_argument('--crop_w', default=1024, type=int, help='Crop width for training images')
    parser.add_argument('--n_classes', default=7, type=int, help='num of classes')
    parser.add_argument('--batch_size', default=12, type=int, help='Number of data for each batch to train')
    parser.add_argument('--save_step', default=50, type=int, help='Number of steps to save predicted results')
    parser.add_argument('--epochs', default=150, type=int, help='Number of sweeps over the dataset to train')
    # args parse
    args = parser.parse_args()
    data_path, crop_h, crop_w,n_classes = args.data_path, args.crop_h, args.crop_w,args.n_classes
    task = args.task
    batch_size, save_step, epochs = args.batch_size, args.save_step, args.epochs
    if not os.path.exists('results'):
        os.mkdir('results')
    # dataset, model setup and optimizer config
    train_data = DUT(root=data_path, split='train', crop_size=(crop_h, crop_w))
    val_data = DUT(root=data_path, split='val')
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=4)
    model = FastSCNN(in_channels=3, num_classes=n_classes).cuda()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    # model profile and loss definition
    flops, params = profile(model, inputs=(torch.randn(1, 3, crop_h, crop_w).cuda(),))
    flops, params = clever_format([flops, params])
    print('# Model Params: {} FLOPs: {}'.format(params, flops))
    loss_criterion = nn.CrossEntropyLoss(ignore_index=255)
    if not os.path.exists(os.path.join("results",task)):
        os.mkdir(os.path.join("results",task))
    # training loop
    results = {'train_loss': [], 'val_loss': [], 'train_mIoU': [], 'train_mAcc': [], 'val_mIoU': [], 'val_mAcc': []}
    best_mIoU = 0.0
    for epoch in range(1, epochs + 1):
        train_loss, train_mIoU,train_mAcc = train_val(task,epoch,model, train_loader, optimizer,n_classes,255)
        # if epoch % save_step == 0:
        #     val_loss, val_mPA = train_val(task, epoch, model, val_loader, None)
        #     torch.save(model.state_dict(), 'results/{}/{}_{}_{}_model.pth'.format(task, epoch, crop_h, crop_w))
        results['train_loss'].append(train_loss)
        results['train_mIoU'].append(train_mIoU)
        results['train_mAcc'].append(train_mAcc)
        val_loss, val_mIoU, val_mAcc = train_val(task, epoch, model, val_loader, None,n_classes,255)
        results['val_loss'].append(val_loss)
        results['val_mIoU'].append(val_mIoU)
        results['val_mAcc'].append(val_mAcc)
        # save statistics
        data_frame = pd.DataFrame(data=results, index=range(1, epoch + 1))
        data_frame.to_csv('results/{}/{}_{}_statistics.csv'.format(task,crop_h, crop_w), index_label='epoch')
        if val_mIoU > best_mIoU:
            best_mIoU = val_mIoU
            torch.save(model.state_dict(), 'results/{}/best_{}_{}_model.pth'.format(task,crop_h, crop_w))