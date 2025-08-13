import os
import json
import argparse
from typing import List, Tuple, Optional, Set

import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from tqdm import tqdm

WEIGHTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "model", "weights"))
os.makedirs(WEIGHTS_DIR, exist_ok=True)


class CSVDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        class_names: Optional[List[str]] = None,
        is_train: bool = False,
        img_size: int = 224,
        image_col: str = "image",
        label_col: str = "label",
        base_dir: Optional[str] = None,
    ):
        df = pd.read_csv(csv_path)

        # Resolve columns (case-insensitive)
        lowered = {c.lower(): c for c in df.columns}
        img_col_key = image_col.lower()
        lbl_col_key = label_col.lower()

        # Fallbacks for common variants
        if img_col_key not in lowered:
            for candidate in ["image_path", "filepath", "path", "file", "img", "imagefile"]:
                if candidate in lowered:
                    img_col_key = candidate
                    break
        if lbl_col_key not in lowered:
            for candidate in ["class", "target", "disease", "label_name", "prognosis", "Case Title", "case_title", "title"]:
                if candidate in lowered:
                    lbl_col_key = candidate
                    break

        if img_col_key not in lowered:
            raise ValueError(
                f"CSV missing image column. Looked for '{image_col}' and common variants. "
                f"Found columns: {list(df.columns)}"
            )
        if lbl_col_key not in lowered:
            raise ValueError(
                f"CSV missing label column. Looked for '{label_col}' and common variants. "
                f"Found columns: {list(df.columns)}"
            )

        path_col = lowered[img_col_key]
        label_col_resolved = lowered[lbl_col_key]

        self.base_dir = base_dir
        self.raw_paths = df[path_col].astype(str).tolist()
        self.paths = [self._resolve_path(p, csv_path) for p in self.raw_paths]
        self.labels = df[label_col_resolved].astype(str).tolist()

        if class_names is None:
            # sort labels for stable ordering
            self.class_names = sorted(sorted(set(self.labels)))
        else:
            self.class_names = class_names
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}
        self.is_train = is_train

        # Transforms: standard ImageNet normalization
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        if is_train:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])

    def _resolve_path(self, p: str, csv_path: str) -> str:
        # Absolute path
        if os.path.isabs(p):
            return p
        # Prefer base_dir if provided
        if self.base_dir:
            return os.path.abspath(os.path.join(self.base_dir, p))
        # Otherwise relative to CSV directory
        csv_dir = os.path.dirname(os.path.abspath(csv_path))
        return os.path.abspath(os.path.join(csv_dir, p))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        label_str = self.labels[idx]
        label = self.class_to_idx[label_str]
        try:
            with Image.open(path) as img:
                img = img.convert('RGB')
                x = self.transform(img)
        except FileNotFoundError:
            raise FileNotFoundError(f"Image not found at resolved path: {path} (from CSV entry: {self.raw_paths[idx]})")
        return x, label


def build_model(num_classes: int) -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def train_one_epoch(model, loader, criterion, optimizer, device) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    running_corrects = 0
    total = 0
    for inputs, labels in tqdm(loader, desc='Train', leave=False):
        inputs = inputs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        _, preds = torch.max(outputs, 1)
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels).item()
        total += inputs.size(0)
    return running_loss / max(1, total), running_corrects / max(1, total)


def evaluate(model, loader, criterion, device) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc='Val', leave=False):
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, preds = torch.max(outputs, 1)
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels).item()
            total += inputs.size(0)
    return running_loss / max(1, total), running_corrects / max(1, total)


def save_artifacts(model: nn.Module, class_names: List[str]):
    model_path = os.path.join(WEIGHTS_DIR, 'model.pt')
    labels_path = os.path.join(WEIGHTS_DIR, 'labels.json')
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    with open(labels_path, 'w', encoding='utf-8') as f:
        json.dump({'classes': class_names}, f, indent=2)
    print(f"Saved model to {model_path} and labels to {labels_path}")


def get_labels_from_csv(csv_path: str, label_col: str = 'label') -> Set[str]:
    if not csv_path:
        return set()
    df = pd.read_csv(csv_path, nrows=1000000)
    lowered = {c.lower(): c for c in df.columns}
    key = label_col.lower()
    if key not in lowered:
        for candidate in ["label", "class", "target", "disease", "label_name", "prognosis", "case title", "case_title", "title"]:
            if candidate in lowered:
                key = candidate
                break
    if key not in lowered:
        return set()
    return set(df[lowered[key]].astype(str).unique().tolist())


def main():
    parser = argparse.ArgumentParser(description='Train disease classifier from CSVs')
    parser.add_argument('--train_csv', required=True, help='Path to training CSV')
    parser.add_argument('--test_csv', required=False, help='Path to testing/validation CSV')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--image_col', type=str, default='image', help='CSV column name for image path')
    parser.add_argument('--label_col', type=str, default='label', help='CSV column name for label')
    parser.add_argument('--base_dir', type=str, default=None, help='Base directory to resolve relative image paths')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Determine class names as union of labels from train and val to avoid KeyError
    labels_train = get_labels_from_csv(args.train_csv, args.label_col)
    labels_val = get_labels_from_csv(args.test_csv, args.label_col)
    class_names = sorted(sorted(labels_train | labels_val))

    # Build datasets
    train_ds = CSVDataset(
        args.train_csv,
        class_names=class_names,
        is_train=True,
        img_size=args.img_size,
        image_col=args.image_col,
        label_col=args.label_col,
        base_dir=args.base_dir,
    )

    if args.test_csv:
        val_ds = CSVDataset(
            args.test_csv,
            class_names=class_names,
            is_train=False,
            img_size=args.img_size,
            image_col=args.image_col,
            label_col=args.label_col,
            base_dir=args.base_dir,
        )
    else:
        val_ds = None

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0) if val_ds else None

    # Build model
    model = build_model(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}")
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        print(f"  Train loss: {train_loss:.4f} | acc: {train_acc:.4f}")
        if val_loader:
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)
            print(f"  Val   loss: {val_loss:.4f} | acc: {val_acc:.4f}")
            if val_acc > best_acc:
                best_acc = val_acc
                save_artifacts(model, class_names)
        else:
            # Save every epoch if no val set
            save_artifacts(model, class_names)

    # Final save
    save_artifacts(model, class_names)


if __name__ == '__main__':
    main()
