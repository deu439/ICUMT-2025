import datetime
from os import environ

import torch
from easydict import EasyDict
from path import Path
from sacred import Experiment
from sacred.observers import MongoObserver
from sacred.settings import SETTINGS

from datasets.get_dataset import get_dataset
from losses.get_loss import get_loss
from models.get_model import get_model
from trainer.get_trainer import get_trainer
from utils.torch_utils import init_seed
from utils.torch_utils import BlockShuffleSampler

mongo_enabled = environ.get('MONGO_SACRED_ENABLED')
mongo_experiment = environ.get('MONGO_SACRED_EXPERIMENT', 'default')
mongo_user = environ.get('MONGO_SACRED_USER')
mongo_pass = environ.get('MONGO_SACRED_PASS')
mongo_host = environ.get('MONGO_SACRED_HOST')

ex = Experiment(mongo_experiment)
if mongo_enabled:
    SETTINGS.DISCOVER_SOURCES = 'dir'   # Store all source files in the base directory
    mongo_url = 'mongodb://{0}:{1}@{2}:27017/' \
                'sacred?authSource=admin'.format(mongo_user, mongo_pass, mongo_host)
    ex.observers.append(MongoObserver(url=mongo_url, db_name='zeminy'))

@ex.config
def config():
    curr_time = datetime.datetime.now().strftime("%y%m%d%H%M%S")
    save_root = Path('./outputs/checkpoints') / curr_time[:6] / curr_time[6:]
    save_root.makedirs_p()

    data = {
        'sum_regions': False,
        'elements': None,
        'concatenate_valid': False,
        'samples': [
            {
                'type': 'csv_spectra',
                'data_path': '/home/deu/Datasets/Zeminy/Synthetic particles/high_res/outputs_1',
                'split': 'train',
            },
            {
                'type': 'csv_spectra',
                'data_path': '/home/deu/Datasets/Zeminy/Synthetic particles/outputs_5',
                'split': 'valid',
            }
        ]
    }
    model = {
        'type': 'resnet1d',
        'layers': [2, 2, 2, 2],
        'block_channels': [64, 128, 256, 512],
        'num_classes': 1,
        'affine_blocks': 4,
        'embedding_size': 16,
        'num_layers': 1,
        'hidden_size': 128,
        'num_channels': 2047,
        'vocab_size': 74,
        'n_embd': 32,
        'n_head': 4,
        'n_block': 3,
    }
    loss = {
        'type': 'cross_entropy',
        'weighted': False,
        'num_classes': 1,
        'gamma': 2.0
    }
    trainer = {
        'type': 'spectra',
        'phases_xml': './datasets/Quartz_sand_forensic_test_pisky.xml',
        'predict_composition': False,
        'batch_size': 32,
        'epoch_num': 30,
        'epoch_size': 0,
        'workers': 4,
        'valid_size': 0,
        'val_freq': 1,
        'lr_decay_start_epoch': 90,
        'lr_decay_factor': 0.95,
        'pretrained_model': None,
        'bias_decay': 0,
        'weight_decay': 1e-6,
        'optim': 'adam',
        'lr': 1e-3,
        'momentum': 0.9,
        'beta': 0.999,
        'n_gpu_use': 1,
        'record_freq': 10,
        'print_freq': 10,
        'save_root': save_root,
        'save_iter': 10,
        'shuffle': True,
        'shuffle_block_size': 1,
        'num_classes': 103,
        'labels': None,
        'evaluate_labels': [],
    }
    augmentation = {
        'contamination': 0.00,
        'resample': False,
        'flip': False,
        'sumpeaks': 0.0,
    }

    # If labels is None, it will be automatically filled with values in the interval [0, num_classes-2]
    if trainer['labels'] is None:
        trainer['labels'] = [i for i in range(0, trainer['num_classes']-1)]
    else:
        trainer['num_classes'] = len(trainer['labels'])

    # Make sure the number of classes is equal in trainer, loss, and model
    loss['num_classes'] = trainer['num_classes']
    model['num_classes'] = trainer['num_classes']

@ex.automain
def main(_config, _log, _run, _seed):
    init_seed(_seed)
    cfg = EasyDict(_config)
    assert(cfg.loss.num_classes == cfg.trainer.num_classes)
    assert(cfg.model.num_classes == cfg.trainer.num_classes)

    _log.info("=> fetching data samples")
    train_set, valid_set = get_dataset(cfg.data, cfg.augmentation)

    valid_len = sum([len(s) for s in valid_set])
    _log.info('{} samples found, {} train samples and {} test samples '.format(
        valid_len + len(train_set),
        len(train_set),
        valid_len))

    sampler = None
    if cfg.trainer.shuffle:
        sampler = BlockShuffleSampler(train_set, block_size=cfg.trainer.shuffle_block_size, shuffle_within_block=False)

    train_loader = torch.utils.data.DataLoader(
        train_set, sampler=sampler, batch_size=cfg.trainer.batch_size,
        num_workers=cfg.trainer.workers, pin_memory=True)

    max_test_batch = 32
    valid_loader = [torch.utils.data.DataLoader(
        s, batch_size=min(max_test_batch, cfg.trainer.batch_size),
        num_workers=min(4, cfg.trainer.workers),
        pin_memory=True, shuffle=False) for s in valid_set]
    valid_size = sum([len(l) for l in valid_loader])

    if cfg.trainer.epoch_size == 0:
        cfg.trainer.epoch_size = len(train_loader)
    if cfg.trainer.valid_size == 0:
        cfg.trainer.valid_size = valid_size
    cfg.trainer.epoch_size = min(cfg.trainer.epoch_size, len(train_loader))
    cfg.trainer.valid_size = min(cfg.trainer.valid_size, valid_size)

    model = get_model(cfg.model)
    _log.info('Model has {} parameters.'.format(model.num_parameters()))

    loss = get_loss(cfg.loss, train_loader, _log)
    trainer = get_trainer(cfg.trainer)(train_loader, valid_loader, model, loss, cfg.trainer, _log, _run)

    trainer.train()