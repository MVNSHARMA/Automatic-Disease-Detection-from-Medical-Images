import os
import json
import argparse
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import random

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import models, transforms
from tqdm import tqdm

WEIGHTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "model", "weights"))
os.makedirs(WEIGHTS_DIR, exist_ok=True)


class MultiCSVDataset(Dataset):
    """Dataset that can handle multiple CSV files with different column structures"""
    
    def __init__(
        self,
        csv_files: List[str],
        class_names: Optional[List[str]] = None,
        is_train: bool = False,
        img_size: int = 224,
        base_dir: Optional[str] = None,
    ):
        self.csv_files = csv_files
        self.base_dir = base_dir
        self.is_train = is_train
        self.img_size = img_size
        
        # Load and combine all CSV files
        self.data = self._load_all_csvs()
        
        if class_names is None:
            # Get unique labels from all datasets
            all_labels = set()
            for _, label in self.data:
                all_labels.add(label)
            self.class_names = sorted(list(all_labels))
        else:
            self.class_names = class_names
            
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}
        
        # Transforms
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        if is_train:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])
    
    def _load_all_csvs(self) -> List[Tuple[str, str]]:
        """Load all CSV files and return list of (image_path, label) tuples"""
        all_data = []
        
        for csv_file in self.csv_files:
            if not os.path.exists(csv_file):
                print(f"Warning: CSV file not found: {csv_file}")
                continue
                
            try:
                df = pd.read_csv(csv_file)
                print(f"Loaded {csv_file}: {len(df)} rows, columns: {list(df.columns)}")
                
                # Auto-detect column names
                img_col, label_col = self._detect_columns(df)
                
                if img_col and label_col:
                    for _, row in df.iterrows():
                        img_path = str(row[img_col])
                        label = str(row[label_col])
                        
                        # Resolve image path
                        resolved_path = self._resolve_path(img_path, csv_file)
                        if resolved_path and os.path.exists(resolved_path):
                            all_data.append((resolved_path, label))
                        else:
                            print(f"Warning: Image not found: {resolved_path} (from {img_path})")
                else:
                    print(f"Warning: Could not detect image/label columns in {csv_file}")
                    
            except Exception as e:
                print(f"Error loading {csv_file}: {e}")
                continue
        
        print(f"Total valid image-label pairs: {len(all_data)}")
        return all_data
    
    def _detect_columns(self, df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
        """Auto-detect image and label columns"""
        columns = [col.lower() for col in df.columns]
        
        # Image column detection
        img_candidates = ['image', 'image_path', 'filepath', 'path', 'file', 'img', 'imagefile', 'filename']
        img_col = None
        for candidate in img_candidates:
            if candidate in columns:
                img_col = df.columns[columns.index(candidate)]
                break
        
        # Label column detection
        label_candidates = ['label', 'class', 'target', 'disease', 'label_name', 'prognosis', 'case title', 'case_title', 'title', 'category']
        label_col = None
        for candidate in label_candidates:
            if candidate in columns:
                label_col = df.columns[columns.index(candidate)]
                break
        
        return img_col, label_col
    
    def _resolve_path(self, img_path: str, csv_file: str) -> Optional[str]:
        """Resolve image path relative to CSV file or base directory"""
        # Absolute path
        if os.path.isabs(img_path):
            return img_path
        
        # Try base directory first
        if self.base_dir:
            base_path = os.path.join(self.base_dir, img_path)
            if os.path.exists(base_path):
                return base_path
        
        # Try relative to CSV directory
        csv_dir = os.path.dirname(os.path.abspath(csv_file))
        csv_relative_path = os.path.join(csv_dir, img_path)
        if os.path.exists(csv_relative_path):
            return csv_relative_path
        
        # Try relative to CSV directory's parent (in case CSV is in a subdirectory)
        csv_parent_dir = os.path.dirname(csv_dir)
        csv_parent_relative_path = os.path.join(csv_parent_dir, img_path)
        if os.path.exists(csv_parent_relative_path):
            return csv_parent_relative_path
        

        
        return None
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img_path, label_str = self.data[idx]
        label = self.class_to_idx[label_str]
        
        try:
            from PIL import Image
            with Image.open(img_path) as img:
                img = img.convert('RGB')
                x = self.transform(img)
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a dummy image if there's an error
            x = torch.zeros(3, self.img_size, self.img_size)
            
        return x, label


def build_model(num_classes: int, model_name: str = 'resnet18') -> nn.Module:
    """Build model with specified architecture"""
    if model_name == 'resnet18':
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif model_name == 'resnet50':
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif model_name == 'efficientnet_b0':
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    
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


def save_artifacts(model: nn.Module, class_names: List[str], model_name: str = 'resnet18'):
    """Save model and labels"""
    model_path = os.path.join(WEIGHTS_DIR, f'{model_name}_model.pt')
    labels_path = os.path.join(WEIGHTS_DIR, f'{model_name}_labels.json')
    
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    
    # Save model
    torch.save(model.state_dict(), model_path)
    
    # Save labels with metadata
    metadata = {
        'classes': class_names,
        'num_classes': len(class_names),
        'model_architecture': model_name,
        'training_date': pd.Timestamp.now().isoformat()
    }
    
    with open(labels_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Saved model to {model_path}")
    print(f"Saved labels to {labels_path}")
    print(f"Classes: {class_names}")


def main():
    parser = argparse.ArgumentParser(description='Train disease classifier from multiple CSV datasets')
    parser.add_argument('--train_csvs', nargs='+', required=True, help='Paths to training CSV files')
    parser.add_argument('--val_csvs', nargs='*', help='Paths to validation CSV files')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--img_size', type=int, default=224, help='Image size')
    parser.add_argument('--base_dir', type=str, help='Base directory for relative image paths')
    parser.add_argument('--model', type=str, default='resnet18', choices=['resnet18', 'resnet50', 'efficientnet_b0'])
    parser.add_argument('--test_split', type=float, default=0.2, help='Validation split if no val_csvs provided')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Set random seed
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create datasets
    train_dataset = MultiCSVDataset(
        csv_files=args.train_csvs,
        is_train=True,
        img_size=args.img_size,
        base_dir=args.base_dir
    )
    
    if args.val_csvs:
        val_dataset = MultiCSVDataset(
            csv_files=args.val_csvs,
            class_names=train_dataset.class_names,
            is_train=False,
            img_size=args.img_size,
            base_dir=args.base_dir
        )
    else:
        # Split training data if no validation set provided
        total_size = len(train_dataset)
        val_size = int(total_size * args.test_split)
        train_size = total_size - val_size
        
        # Create indices for splitting
        indices = list(range(total_size))
        random.shuffle(indices)
        
        train_indices = indices[:train_size]
        val_indices = indices[train_size:]
        
        # Create new datasets with the same class information
        train_dataset = torch.utils.data.Subset(train_dataset, train_indices)
        val_dataset = torch.utils.data.Subset(train_dataset, val_indices)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Number of classes: {len(train_dataset.dataset.class_names)}")
    print(f"Classes: {train_dataset.dataset.class_names}")
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    # Get class names from the original dataset
    if hasattr(train_dataset, 'dataset'):
        class_names = train_dataset.dataset.class_names
    else:
        class_names = train_dataset.class_names
    
    # Build model
    model = build_model(len(class_names), args.model).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
    
    print(f"Training {args.model} model...")
    
    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        
        # Training
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        print(f"  Train loss: {train_loss:.4f} | acc: {train_acc:.4f}")
        
        # Validation
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(f"  Val   loss: {val_loss:.4f} | acc: {val_acc:.4f}")
        
        # Learning rate scheduling
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        print(f"  Learning rate: {current_lr:.6f}")
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            save_artifacts(model, class_names, args.model)
            print(f"  New best model saved! (acc: {best_acc:.4f})")
    
    # Final save
    save_artifacts(model, class_names, args.model)
    print(f"\nTraining completed! Best validation accuracy: {best_acc:.4f}")


if __name__ == '__main__':
    main()

