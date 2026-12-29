# -----------------
# DATASET ROOTS (every root can be overridden via environment variables for
# Kaggle, Colab, Modal, Linux A6000, or Windows local runs).
# -----------------
import os as _os

cifar_10_root = _os.environ.get('SEAL_CIFAR10_ROOT', _os.environ.get('SIMGCD_CIFAR10_ROOT', '{DATA_PATH}/cifar10'))
cifar_100_root = _os.environ.get('SEAL_CIFAR100_ROOT', _os.environ.get('SIMGCD_CIFAR100_ROOT', '{DATA_PATH}/cifar100'))
cub_root = _os.environ.get('SEAL_CUB_ROOT', _os.environ.get('SIMGCD_CUB_ROOT', '{DATA_PATH}/cub'))
aircraft_root = _os.environ.get('SEAL_AIRCRAFT_ROOT', _os.environ.get('SIMGCD_AIRCRAFT_ROOT', '{DATA_PATH}/fgvc-aircraft-2013b'))
car_root = _os.environ.get('SEAL_SCARS_ROOT', _os.environ.get('SIMGCD_SCARS_ROOT', '{DATA_PATH}/cars'))
herbarium_dataroot = _os.environ.get('SEAL_HERBARIUM_ROOT', _os.environ.get('SIMGCD_HERBARIUM_ROOT', '{DATA_PATH}/herbarium_19'))
imagenet_root = _os.environ.get('SEAL_IMAGENET_ROOT', _os.environ.get('SIMGCD_IMAGENET_ROOT', '{DATA_PATH}/ImageNet/ILSVRC12/'))
rp2k_root = _os.environ.get('SEAL_RP2K_ROOT', _os.environ.get('SIMGCD_RP2K_ROOT', '{DATA_PATH}/RP2k'))
pets_root = _os.environ.get('SEAL_PETS_ROOT', '{DATA_PATH}/oxford_pets')

dino_pretrain_path = _os.environ.get('SEAL_DINO_PATH', '{DATA_PATH}/dino_vitbase16_pretrain.pth')
dinov2_pretrain_path = _os.environ.get('SEAL_DINOV2_PATH', '{DATA_PATH}/dinov2_vitb14_reg4_pretrain.pth')

# OSR Split dir
osr_split_dir = 'data/ssb_splits'

# -----------------
# OTHER PATHS
# -----------------
exp_root = _os.environ.get('SEAL_EXP_ROOT', 'dev_outputs')  # All logs and checkpoints will be saved here
