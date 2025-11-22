# Classification of Mineral Phases in Unpolished Samples Using a Transformer Neural Network
This is the official repository that hosts the code to the ICUMT 2025 paper "Classification of Mineral Phases in 
Unpolished Samples Using a Transformer Neural Network".  Preprint of the article is available in the repository root.

The implementation is based on [PyTorch](https://pytorch.org), and we use [Sacred](https://sacred.readthedocs.io)
to keep track of hyperparameter settings and to log metrics and loss values.


***Warning: We are not able to share the real data that was used in the paper due to their confidentiality. Replicating the 
results in Table II is thus not strictly possible.***

![ResNet3D and Transformer architectures](transformer_resnet.png)

## Directory structure
- checkpoints: Pretrained checkpoints of the UNet, ResNet3D and Transformer.
- configs: Json configuration files that contain training hyperparameters and dataset options.
- data: Synthetic data samples.
- datasets: Implementation of custom PyTorch datasets.
- losses: Implementation of loss functions.
- models: Implementation of neural network models.
- trainer: Implementation of trainers.
- utils: Some auxiliary functions.
- train.py: The main training script.

## How to use the code
### Prepare environment
Install the required packages
```shell
pip3 install -r requirements.txt
```

### Training
To train from scratch on synthetic data, run
```shell
# Training transformer on synthetic data
python train.py with configs/transformer.yaml configs/synthetic_5x5.yaml

# Training resnet3d on synthetic data
python train.py with configs/resnet3d.yaml configs/synthetic_5x5.yaml

# Training unet on synthetic data
python train.py with configs/unet2d.yaml configs/synthetic_32x32.yaml
```

In order to keep track of the hyperparameters, loss value, classification accuracy, etc., install 
[MongoDB](https://www.mongodb.com) and set the following environment variables before running the training.
```shell
export MONGO_SACRED_ENABLED=1
export MONGO_SACRED_HOST="localhost"
export MONGO_SACRED_USER="username"
export MONGO_SACRED_PASS="password"
export MONGO_SACRED_EXPERIMENT="Transformer" # Experiment name visible in the omniboard
```

### Evaluation of a saved checkpoint
To evaluate a saved checkpoint on synthetic data, run
```shell
# Evaluating transformer on synthetic data
python train.py with configs/transformer.yaml configs/synthetic_5x5.yaml 'trainer.epoch_num=0' 'trainer.pretrained_model=checkpoints/transformer-synthetic_5x5.pth.tar'

# Evaluating resnet3d on synthetic data
python train.py with configs/resnet3d.yaml configs/synthetic_5x5.yaml 'trainer.epoch_num=0' 'trainer.pretrained_model=checkpoints/resnet3d-synthetic_5x5.pth.tar'

# Evaluating unet on synthetic data
python train.py with configs/unet2d.yaml configs/synthetic_32x32.yaml 'trainer.epoch_num=0' 'trainer.pretrained_model=checkpoints/unet-synthetic_32x32.pth.tar'
```