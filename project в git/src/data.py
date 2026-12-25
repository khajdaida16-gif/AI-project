from pathlib import Path
from typing import Optional, Sequence

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms


CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
SELECTED_IDS = (3, 5, 7)
SELECTED_NAMES = [CLASS_NAMES[i] for i in SELECTED_IDS]
DEFAULT_CLASSES = SELECTED_IDS


def denorm(img_tensor):
    return (img_tensor * 0.5 + 0.5).clamp(0, 1)


def _filter_classes(ds, classes: Optional[Sequence[int]]):
    if classes is None:
        return ds
    keep_set = {int(c) for c in classes}
    keep = [i for i, y in enumerate(ds.targets) if int(y) in keep_set]
    return Subset(ds, keep)


class _RemapLabels(torch.utils.data.Dataset):
    """Переводит исходные метки CIFAR (например 3/5/7) в индексы 0..N-1."""

    def __init__(self, base, mapping: dict):
        self.base = base
        self.mapping = mapping

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]
        return x, self.mapping[int(y)]


class SRPairDataset(torch.utils.data.Dataset):
    def __init__(self, base, scale: int = 2, hr_size: int = 32):
        self.base = base
        self.scale = scale
        self.hr_size = hr_size

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        hr, label = self.base[idx]
        lr_size = self.hr_size // self.scale
        lr = F.interpolate(
            hr.unsqueeze(0),
            size=(lr_size, lr_size),
            mode="bicubic",
            align_corners=False,
        ).squeeze(0)
        return lr, hr, label


def get_dataloaders(
    dataset: str = "cifar10",
    data_dir: str = "./data",
    img_size: int = 32,
    batch_size: int = 128,
    num_workers: int = 2,
    val_ratio: float = 0.1,
    seed: int = 42,
    classes: Optional[Sequence[int]] = DEFAULT_CLASSES,
    train_eval_size: Optional[int] = None,
):
    if dataset.lower() != "cifar10":
        raise ValueError(f"Only cifar10 is supported, got: {dataset}")

    data_dir = Path(data_dir)
    train_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    train_full_aug = datasets.CIFAR10(root=str(data_dir), train=True, download=True, transform=train_transform)
    train_full_eval = datasets.CIFAR10(root=str(data_dir), train=True, download=True, transform=eval_transform)
    test_set = datasets.CIFAR10(root=str(data_dir), train=False, download=True, transform=eval_transform)

    train_full_aug = _filter_classes(train_full_aug, classes)
    train_full_eval = _filter_classes(train_full_eval, classes)
    test_set = _filter_classes(test_set, classes)

    # Ремап меток в 0..N-1 для класс-условной генерации.
    if classes is not None:
        mapping = {int(c): i for i, c in enumerate(classes)}
        train_full_aug = _RemapLabels(train_full_aug, mapping)
        train_full_eval = _RemapLabels(train_full_eval, mapping)
        test_set = _RemapLabels(test_set, mapping)

    val_size = int(len(train_full_aug) * val_ratio)
    train_size = len(train_full_aug) - val_size
    generator = torch.Generator().manual_seed(seed)
    # одинаковое разбиение индексов для train/val
    train_set, _ = random_split(train_full_aug, [train_size, val_size], generator=generator)
    generator = torch.Generator().manual_seed(seed)
    _, val_set = random_split(train_full_eval, [train_size, val_size], generator=generator)

    train_eval_set = Subset(train_full_eval, train_set.indices)
    if train_eval_size is not None:
        n = min(int(train_eval_size), len(train_eval_set))
        train_eval_set = Subset(train_eval_set, list(range(n)))

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    train_eval_loader = DataLoader(train_eval_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return {
        "train": train_loader,
        "train_eval": train_eval_loader,
        "val": val_loader,
        "test": test_loader,
        "img_channels": 3,
        "classes": list(classes) if classes is not None else list(range(10)),
        "num_classes": len(classes) if classes is not None else 10,
        "class_names": [CLASS_NAMES[int(c)] for c in classes] if classes is not None else CLASS_NAMES,
        "train_size": len(train_set),
        "train_eval_size": len(train_eval_set),
        "val_size": len(val_set),
        "test_size": len(test_set),
    }


def get_sr_dataloaders(
    data_dir: str = "./data",
    img_size: int = 32,
    scale: int = 2,
    classes: Sequence[int] = DEFAULT_CLASSES,
    batch_size: int = 64,
    num_workers: int = 2,
    val_ratio: float = 0.1,
    seed: int = 42,
):
    base = get_dataloaders(
        dataset="cifar10",
        data_dir=data_dir,
        img_size=img_size,
        batch_size=batch_size,
        num_workers=num_workers,
        val_ratio=val_ratio,
        seed=seed,
        classes=classes,
    )

    def wrap(loader, shuffle):
        return DataLoader(
            SRPairDataset(loader.dataset, scale=scale, hr_size=img_size),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True,
        )

    return {
        "train": wrap(base["train"], True),
        "val": wrap(base["val"], False),
        "test": wrap(base["test"], False),
        "img_channels": 3,
        "classes": list(classes),
        "scale": scale,
        "lr_size": img_size // scale,
        "hr_size": img_size,
        "train_size": base["train_size"],
        "val_size": base["val_size"],
        "test_size": base["test_size"],
    }
