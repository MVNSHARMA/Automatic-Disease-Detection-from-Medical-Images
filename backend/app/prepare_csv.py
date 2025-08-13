import os
import csv
import argparse
import random
from pathlib import Path
from typing import List

VALID_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}


def list_images(root: Path, exts: List[str]) -> List[Path]:
    imgs = []
    for cls_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        for p in cls_dir.rglob('*'):
            if p.is_file() and p.suffix.lower() in exts:
                imgs.append(p)
    return imgs


def main():
    parser = argparse.ArgumentParser(description='Prepare training/testing CSVs from class-subfolders dataset.')
    parser.add_argument('--dataset_dir', required=True, help='Path to dataset root. Structure: dataset/class_name/*.jpg')
    parser.add_argument('--out_train_csv', required=True, help='Output path for training CSV')
    parser.add_argument('--out_test_csv', required=True, help='Output path for testing CSV')
    parser.add_argument('--test_split', type=float, default=0.2, help='Fraction for test split (0-1)')
    parser.add_argument('--shuffle_seed', type=int, default=42, help='Random seed for shuffling')
    args = parser.parse_args()

    root = Path(args.dataset_dir).expanduser().resolve()
    if not root.exists():
        raise SystemExit(f"Dataset directory not found: {root}")

    # Collect images
    paths = list_images(root, list(VALID_EXTS))
    if not paths:
        raise SystemExit(f"No images found in {root} with exts {sorted(VALID_EXTS)}")

    # Build rows (absolute paths recommended)
    rows = []
    for p in paths:
        try:
            label = p.parent.name
        except Exception:
            continue
        rows.append((str(p), label))

    random.seed(args.shuffle_seed)
    random.shuffle(rows)

    n_total = len(rows)
    n_test = int(n_total * args.test_split)
    test_rows = rows[:n_test]
    train_rows = rows[n_test:]

    # Ensure output dirs
    Path(args.out_train_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_test_csv).parent.mkdir(parents=True, exist_ok=True)

    # Write CSVs with headers: image,label
    for out_path, data in [(args.out_train_csv, train_rows), (args.out_test_csv, test_rows)]:
        with open(out_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['image', 'label'])
            for img_path, label in data:
                w.writerow([img_path, label])
        print(f"Wrote {len(data)} rows to {out_path}")


if __name__ == '__main__':
    main()

