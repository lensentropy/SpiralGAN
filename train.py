from torch.backends import cudnn
cudnn.benchmark = True
from model_MRBD import Model
from options.train_options import Options
from dataset.data_loader import TrainDataLoader

if __name__ == '__main__':
    config = Options().param_setting()
    train_loader = TrainDataLoader(config.data_dir, config.batch_size, config.image_size,
                                   config.crop_size, config.num_workers)()

    val_loader = TrainDataLoader(config.data_dir, 1)()

    model = Model(train_loader, val_loader, config)
    model.train()

