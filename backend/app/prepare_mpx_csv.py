import os
import csv
import json
import argparse
import random
from pathlib import Path
from typing import Dict, List, Tuple

"""
Generate Training.csv and Testing.csv for the MPX dataset structure:
- base_dir/
    images/ <image_id>.png
    Case_topic.json
    Descriptions.json

We map each image_id to a label using Case_topic.json. Choose label:
- case_title: entry['Case']['Title'] (default)
- topic: entry['Topic']
"""

def load_case_topic(path: Path) -> List[dict]:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def collect_image_labels(base_dir: Path, label_field: str = 'case_title') -> List[Tuple[str, str]]:
    images_dir = base_dir / 'images'
    case_topic_path = base_dir / 'Case_topic.json'
    if not images_dir.exists():
        raise SystemExit(f"images directory not found: {images_dir}")
    if not case_topic_path.exists():
        raise SystemExit(f"Case_topic.json not found at: {case_topic_path}")

    cases = load_case_topic(case_topic_path)
    rows: List[Tuple[str, str]] = []

    # Iterate cases and collect image ids across known modality arrays
    for entry in cases:
        # Determine label
        if label_field == 'topic':
            label = entry.get('Topic')
        else:
            # default to case title
            label = (entry.get('Case') or {}).get('Title')
        if not label:
            # fallback to Topic if missing
            label = entry.get('Topic') or 'unknown'

        # Modality arrays may include TAC/MRI/US/etc.
        for key, value in entry.items():
            if not isinstance(value, list):
                continue
            # value contains image ids like 'MPX1009_synpic46283'
            for img_id in value:
                img_path_png = images_dir / f"{img_id}.png"
                img_path_jpg = images_dir / f"{img_id}.jpg"
                img_path_jpeg = images_dir / f"{img_id}.jpeg"
                img_path = None
                for p in (img_path_png, img_path_jpg, img_path_jpeg):
                    if p.exists():
                        img_path = p
                        break
                if img_path is None:
                    continue
                rows.append((str(img_path), label))

    return rows


def write_csv(path: Path, rows: List[Tuple[str, str]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['image', 'label'])
        for img, label in rows:
            w.writerow([img, label])


def main():
    ap = argparse.ArgumentParser(description='Prepare Training/Testing CSVs from MPX dataset JSONs')
    ap.add_argument('--base_dir', required=True, help='Base directory containing images/, Case_topic.json, Descriptions.json')
    ap.add_argument('--out_train_csv', required=True)
    ap.add_argument('--out_test_csv', required=True)
    ap.add_argument('--label_field', choices=['case_title', 'topic'], default='case_title')
    ap.add_argument('--test_split', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    base_dir = Path(args.base_dir).expanduser().resolve()
    rows = collect_image_labels(base_dir, label_field=args.label_field)
    if not rows:
        raise SystemExit('No labeled images found. Ensure Case_topic.json maps to files in images/.')

    random.seed(args.seed)
    random.shuffle(rows)
    n_total = len(rows)
    n_test = max(1, int(n_total * args.test_split))
    test_rows = rows[:n_test]
    train_rows = rows[n_test:]

    write_csv(Path(args.out_train_csv), train_rows)
    write_csv(Path(args.out_test_csv), test_rows)

    print(f"Prepared train: {len(train_rows)} | test: {len(test_rows)}")


if __name__ == '__main__':
    main()

