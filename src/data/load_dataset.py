import sys
sys.path.append('./')

import os, shutil

import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import random

from pathlib import Path
from torch.utils.data import Dataset

from src.utils.config_loader import load_config


config = load_config('scripts/configs/configs.toml')
dataset_path = config["path"]["dataset"]
batch_size = config["training"]["batch_size"]
dataset_name = config["training"]["dataset"]

def load_dataset(dataset_name):
    """
    Load dataset based on the dataset_name specified in the config.
    Supported datasets: 'MNIST', 'CIFAR10', 'CIFAR100', 'STL10', 'SVHN', 'TinyImageNet'.
    """
    if dataset_name == "MNIST":
        return load_mnist_data(config)
    elif dataset_name in ["CIFAR10", "CIFAR100"]:
        return load_cifar_data(config, dataset=dataset_name)
    elif dataset_name == "Food101":
        return load_food101_data(config)
    elif dataset_name == "ImageNet1K":
        return load_imagenet_1k_data(config)
    elif dataset_name == "Caltech256":
        return load_caltech256_data(config)
    elif dataset_name == "OxfordPet":
        return load_oxford_iiit_pet_data()
    elif dataset_name == "Flowers102":
        return load_flowers102_data()
    elif dataset_name == "Cub200":
        return load_cub200_data(config)
    elif dataset_name == "STL10":
        return load_stl10_data(config)
    elif dataset_name == "SVHN":
        return load_svhn_data(config)
    elif dataset_name == "TinyImageNet":
        return load_tiny_imagenet_data(config)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

def load_mnist_data(config):

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_dataset = datasets.MNIST(root=dataset_path, train=True, transform=transform, download=True)
    test_dataset = datasets.MNIST(root=dataset_path, train=False, transform=transform, download=True)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader


def load_cifar_data(config, dataset="CIFAR10", num_data=None):
    if dataset == "CIFAR10":
        DatasetClass = datasets.CIFAR10
    elif dataset == "CIFAR100":
        DatasetClass = datasets.CIFAR100
    else:
        raise ValueError("Invalid dataset name. Choose 'CIFAR10', 'CIFAR100'.")

    dataset = DatasetClass(dataset_path,
                           train=True, download=True,
                           transform=transforms.Compose(
                               [transforms.ToTensor()]))

    mean = dataset.data.mean(axis=(0, 1, 2)) / 255
    std = dataset.data.std(axis=(0, 1, 2)) / 255

    train_transform = transforms.Compose([
        # transforms.Resize(32),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    test_transform = transforms.Compose([
        # transforms.Resize(32),
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    train = DatasetClass(dataset_path, train=True, download=True,
                                    transform=train_transform)
    test = DatasetClass(dataset_path, train=False, download=True,
                                        transform=test_transform)

    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True,
                              num_workers=18, pin_memory=True)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False,
                             num_workers=18, pin_memory=True)

    return train_loader, test_loader

def load_food101_data(config):
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    train_ds = datasets.Food101(root=dataset_path, split='train', download=True, transform=train_transform)
    test_ds = datasets.Food101(root=dataset_path, split='test', download=True, transform=test_transform)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=24, pin_memory=True
    )
    test_loader  = DataLoader(
        test_ds,  batch_size=batch_size, shuffle=False,
        num_workers=24, pin_memory=True
    )
    return train_loader, test_loader

def load_imagenet_1k_data(config):
    base    = config["path"]["dataset"]
    root    = os.path.join(base, "ImageNet")
    devkit  = os.path.join(root, "ILSVRC2012_devkit_t12", "data")
    val_dir = os.path.join(root, "val")
    train_dir = os.path.join(root, "train")

    # 1) Grab the 1k synsets by listing the 'train' subfolders
    #    This will be something like ['n01440764', 'n01443537', …] length 1000
    synsets = sorted(d for d in os.listdir(train_dir)
                     if os.path.isdir(os.path.join(train_dir, d)))
    assert len(synsets) == 1000, f"Expected 1000 class-folders under {train_dir}, got {len(synsets)}"

    # 2) Read the ground-truth labels for the 50 000 val images
    gt_path = os.path.join(devkit, "ILSVRC2012_validation_ground_truth.txt")
    gt      = [int(x)-1 for x in open(gt_path)]  # 1-based → 0-based

    # 3) Reorganize val/ into synset subfolders (once only)
    first = synsets[0]
    if not os.path.isdir(os.path.join(val_dir, first)):
        for idx, fname in enumerate(sorted(os.listdir(val_dir))):
            if not fname.lower().endswith(".jpeg"):
                continue
            cls = synsets[gt[idx]]
            dst = os.path.join(val_dir, cls)
            os.makedirs(dst, exist_ok=True)
            shutil.move(os.path.join(val_dir, fname),
                        os.path.join(dst, fname))

    # 4) Define your transforms
    mean = (0.485, 0.456, 0.406)
    std  = (0.229, 0.224, 0.225)
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # 5) Create the standard torchvision datasets & loaders
    train_ds = datasets.ImageNet(root=root, split="train",
                                 download=False, transform=train_tf)
    val_ds   = datasets.ImageNet(root=root, split="val",
                                 download=False, transform=val_tf)

    batch = config["training"]["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True,
                              num_workers=24, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch, shuffle=False,
                              num_workers=24, pin_memory=True)

    return train_loader, val_loader


def load_caltech256_data(config):
    data_dir = os.path.join(dataset_path, 'caltech-256')

    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    full_dataset = datasets.ImageFolder(root=data_dir, transform=train_transform)
    all_indices = list(range(len(full_dataset)))
    train_size = int(0.8 * len(all_indices))
    test_size = len(all_indices) - train_size
    train_ds, test_ds = random_split(full_dataset, [train_size, test_size])

    test_ds.dataset.transform = test_transform  # Apply test transform to test dataset

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=24, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=24, pin_memory=True)

    return train_loader, test_loader

def load_oxford_iiit_pet_data():
    # data_dir = os.path.join(dataset_path, 'oxford-iiit-pet')

    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    
    train_ds = datasets.OxfordIIITPet(root=dataset_path, split='trainval', target_types='category', transform=train_transform, download=True)
    test_ds = datasets.OxfordIIITPet(root=dataset_path, split='test', target_types='category', transform=test_transform, download=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=24, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=24, pin_memory=True)

    return train_loader, test_loader

def load_flowers102_data():
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    train_ds = datasets.Flowers102(root=dataset_path, split='train', transform=train_transform, download=True)
    test_ds = datasets.Flowers102(root=dataset_path, split='test', transform=test_transform, download=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=24, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=24, pin_memory=True)

    return train_loader, test_loader

def load_cub200_data(config):
    # ---- 1) Paths & transforms ----
    data_dir    = os.path.join(dataset_path, 'cub-200-2011')
    images_dir  = os.path.join(data_dir, 'images')
    imgs_txt    = os.path.join(data_dir, 'images.txt')
    split_txt   = os.path.join(data_dir, 'train_test_split.txt')

    mean = (0.485, 0.456, 0.406)
    std  = (0.229, 0.224, 0.225)

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # ---- 2) Load base ImageFolder (no transform) ----
    base_ds = datasets.ImageFolder(root=images_dir, transform=None)

    # ---- 3) Read images.txt → id_to_relpath ----
    id_to_rel = {}
    with open(imgs_txt, 'r') as f:
        for line in f:
            idx, rel = line.strip().split(maxsplit=1)
            id_to_rel[int(idx)] = rel.replace('\\', '/')

    # ---- 4) Read train_test_split.txt → id_to_flag ----
    id_to_flag = {}
    with open(split_txt, 'r') as f:
        for line in f:
            idx, flag = line.strip().split()
            id_to_flag[int(idx)] = int(flag)

    # ---- 5) Build relpath → dataset-index mapping ----
    rel2idx = {
        os.path.relpath(path, images_dir).replace(os.sep, '/'): i
        for i, (path, _) in enumerate(base_ds.samples)
    }

    # ---- 6) Populate train_idx / test_idx via official split ----
    train_idx, test_idx = [], []
    for img_id, is_train in id_to_flag.items():
        rel = id_to_rel[img_id]  # the same form as in rel2idx keys
        ds_i = rel2idx.get(rel)
        if ds_i is None:
            raise KeyError(f"CUB entry not found on disk: {rel}")
        (train_idx if is_train else test_idx).append(ds_i)

    # ---- 6) Create Subsets with proper transforms ----
    train_ds = Subset(
        datasets.ImageFolder(root=images_dir, transform=train_transform),
        train_idx
    )
    test_ds = Subset(
        datasets.ImageFolder(root=images_dir, transform=test_transform),
        test_idx
    )

    # ---- 7) Wrap in DataLoaders ----
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=24, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds,  batch_size=batch_size, shuffle=False,
        num_workers=24, pin_memory=True
    )

    return train_loader, test_loader

def load_stl10_data(config):
    transform = transforms.Compose([
        transforms.Resize(96),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5),
                             (0.5, 0.5, 0.5))
    ])

    train_dataset = datasets.STL10(root=dataset_path, split='train', transform=transform, download=True)
    test_dataset = datasets.STL10(root=dataset_path, split='test', transform=transform, download=True)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader

def load_svhn_data(config):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4377, 0.4438, 0.4728),
                             (0.1980, 0.2010, 0.1970))
    ])

    train_dataset = datasets.SVHN(root=dataset_path, split='train', transform=transform, download=True)
    test_dataset = datasets.SVHN(root=dataset_path, split='test', transform=transform, download=True)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader

def load_tiny_imagenet_data(config):
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5),
                             (0.5, 0.5, 0.5))
    ])

    train_dataset = datasets.ImageFolder(root=os.path.join(dataset_path, 'train'), transform=transform)
    split_dir = os.path.join(dataset_path, 'val')
    val_dataset = TinySplitDataset(split_dir=split_dir,
                                   wnids_file=os.path.join(dataset_path, 'wnids.txt'),
                                   ann_file=os.path.join(split_dir, 'val_annotations.txt'),
                                   transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader

class TinySplitDataset(Dataset):
    def __init__(self, split_dir, wnids_file, ann_file, transform=None):
        """
        split_dir: e.g. ".../tiny-imagenet-200/val" (or /test if structured similarly)
        wnids_file: path to "wnids.txt"
        ann_file: path to "val_annotations.txt" (format: "img   wnid   ...")
        """
        # load wnid→idx map
        with open(wnids_file) as f:
            wnids = [w.strip() for w in f]
        self.wnid_to_idx = {wn: i for i, wn in enumerate(wnids)}

        # read annotations
        img_dir = os.path.join(split_dir, 'images')
        self.samples = []
        with open(ann_file) as f:
            for line in f:
                img, wnid, *rest = line.split()
                self.samples.append((
                    os.path.join(img_dir, img),
                    self.wnid_to_idx[wnid]
                ))

        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label

def load_cifar_C_data(config, corruption_type=None, severity=None):
    data_params = config['data_params']
    model_params = config['model_params']

    data_path = data_params["data_dir"]
    batch_size = model_params["batch_size"]

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    test_dataset = CIFAR10CDataset(root=data_path,
                                    corruption_type=corruption_type,
                                    transform=transform,
                                    severity=severity
                                    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return test_loader

class CIFAR10CDataset(Dataset):
    def __init__(self,
                 root,
                 corruption_type: str = 'gaussian_noise',
                 severity: int = 1,
                 transform=None):
        """
        root: data_dir (상위 폴더, e.g. ./dataset)
        corruption_type: 'gaussian_noise', 'shot_noise', …
        severity: 1~5
        """
        data_path   = os.path.join(root, "CIFAR-10-C", f"{corruption_type}.npy")
        labels_path = os.path.join(root, "CIFAR-10-C", "labels.npy")

        # 1) 전체 50k장 불러오기
        full_data   = np.load(data_path)   # shape (50000,32,32,3)
        labels      = np.load(labels_path) # shape (10000,)

        # 2) severity 별로 10k씩 슬라이스
        if not (1 <= severity <= 5):
            raise ValueError("severity must be in [1,5]")
        per_level = full_data.shape[0] // 5  # ==10000
        start     = (severity-1) * per_level
        end       = severity * per_level

        self.images = full_data[start:end]  # shape (10000,32,32,3)
        self.labels = labels[start:end]     # shape (10000,)
        
        self.transform = transform

    def __len__(self):
        # 이제 images, labels 모두 10,000장으로 맞췄으니
        return len(self.labels)
    
    def __getitem__(self, idx):
        image, label = self.images[idx], self.labels[idx]
        image = Image.fromarray(image)

        if self.transform is not None:
            image = self.transform(image)
            
        return image, label

def show_corrupted_samples(test_loader, classes, n=16):
    """
    Grab one batch from test_loader, un-normalize, and plot n corrupted images in a grid.
    """
    data_iter = iter(test_loader)
    images, labels = next(data_iter)
    images, labels = images[:n], labels[:n]
    # un-normalize: x = x*std + mean
    imgs = images * 0.5 + 0.5
    imgs = imgs.cpu().numpy().transpose(0,2,3,1)  # to HWC
    
    grid_size = int(np.ceil(np.sqrt(n)))
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(grid_size*2, grid_size*2))
    axes = axes.flatten()
    for i in range(n):
        axes[i].imshow(imgs[i])
        axes[i].set_title(classes[labels[i]])
        axes[i].axis('off')
    for ax in axes[n:]:
        ax.axis('off')
    plt.tight_layout()
    plt.show()


def show_label_corruptions(idx, severity, data_dir):
    # 1) corruption 타입 리스트
    c10c_dir = Path(data_dir) / "CIFAR-10-C"
    corruption_types = sorted(
        [p.stem for p in c10c_dir.glob("*.npy") if p.name!="labels.npy"]
    )  # length 15

    # 2) 이미지 불러오기
    imgs = []
    for corruption in corruption_types:
        arr = np.load(str(c10c_dir / f"{corruption}.npy")).reshape(5,10000,32,32,3)
        imgs.append(arr[severity-1, idx])

    # 3) 3x5 그리드 생성
    fig, axes = plt.subplots(3, 5, figsize=(5*2, 3*2))
    axes = axes.flatten()

    # 4) 각 축에 이미지 표시
    for ax, img_arr, ctype in zip(axes, imgs, corruption_types):
        ax.imshow(img_arr)
        ax.set_title(f"{ctype}", fontsize=6)
        ax.axis("off")

    plt.tight_layout()
    plt.show()