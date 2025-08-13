#!/usr/bin/env python3
"""
Dataset preparation script for multiple CSV files
This script helps organize and prepare your CSV datasets for training
"""

import os
import pandas as pd
import argparse
from pathlib import Path
from typing import List, Dict, Tuple
import json


def analyze_csv(csv_path: str) -> Dict:
    """Analyze a CSV file and return useful information"""
    try:
        df = pd.read_csv(csv_path)
        
        # Detect column types
        img_col, label_col = detect_columns(df)
        
        # Count unique labels
        if label_col:
            unique_labels = df[label_col].nunique()
            label_counts = df[label_col].value_counts().to_dict()
        else:
            unique_labels = 0
            label_counts = {}
        
        # Check image paths
        if img_col:
            valid_images = 0
            total_images = len(df)
            
            for img_path in df[img_col]:
                if pd.isna(img_path):
                    continue
                    
                # Try to resolve path
                resolved_path = resolve_image_path(str(img_path), csv_path)
                if resolved_path and os.path.exists(resolved_path):
                    valid_images += 1
        else:
            valid_images = 0
            total_images = 0
        
        return {
            'file': csv_path,
            'total_rows': len(df),
            'columns': list(df.columns),
            'image_column': img_col,
            'label_column': label_col,
            'unique_labels': unique_labels,
            'label_counts': label_counts,
            'valid_images': valid_images,
            'total_images': total_images,
            'image_ratio': valid_images / max(1, total_images)
        }
        
    except Exception as e:
        return {
            'file': csv_path,
            'error': str(e)
        }


def detect_columns(df: pd.DataFrame) -> Tuple[str, str]:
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


def resolve_image_path(img_path: str, csv_file: str) -> str:
    """Resolve image path relative to CSV file"""
    # Absolute path
    if os.path.isabs(img_path):
        return img_path
    
    # Relative to CSV directory
    csv_dir = os.path.dirname(os.path.abspath(csv_file))
    return os.path.join(csv_dir, img_path)


def create_training_config(csv_files: List[str], output_dir: str, base_dir: str = None):
    """Create a training configuration file"""
    config = {
        'datasets': [],
        'training': {
            'epochs': 15,
            'batch_size': 16,
            'learning_rate': 1e-3,
            'image_size': 224,
            'model': 'resnet18',
            'validation_split': 0.2
        },
        'base_directory': base_dir
    }
    
    for csv_file in csv_files:
        analysis = analyze_csv(csv_file)
        if 'error' not in analysis:
            config['datasets'].append(analysis)
    
    # Save config
    config_path = os.path.join(output_dir, 'training_config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"Training configuration saved to: {config_path}")
    return config


def generate_training_commands(csv_files: List[str], output_dir: str):
    """Generate example training commands"""
    commands = []
    
    # Single dataset training
    for csv_file in csv_files:
        cmd = f"python -m app.multi_train --train_csvs {csv_file} --epochs 10 --batch_size 16"
        commands.append(f"# Train on {os.path.basename(csv_file)}")
        commands.append(cmd)
        commands.append("")
    
    # Multi-dataset training
    if len(csv_files) > 1:
        train_csvs = " ".join(csv_files)
        cmd = f"python -m app.multi_train --train_csvs {train_csvs} --epochs 15 --batch_size 16 --model resnet50"
        commands.append("# Multi-dataset training (recommended)")
        commands.append(cmd)
        commands.append("")
    
    # Save commands to file
    commands_path = os.path.join(output_dir, 'training_commands.txt')
    with open(commands_path, 'w') as f:
        f.write("\n".join(commands))
    
    print(f"Training commands saved to: {commands_path}")


def main():
    parser = argparse.ArgumentParser(description='Prepare and analyze CSV datasets for training')
    parser.add_argument('--csv_files', nargs='+', required=True, help='Paths to CSV files')
    parser.add_argument('--output_dir', default='./dataset_prep', help='Output directory for analysis')
    parser.add_argument('--base_dir', help='Base directory for relative image paths')
    parser.add_argument('--create_config', action='store_true', help='Create training configuration file')
    parser.add_argument('--generate_commands', action='store_true', help='Generate training commands')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("🔍 Analyzing CSV datasets...")
    print("=" * 60)
    
    # Analyze each CSV file
    all_analyses = []
    for csv_file in args.csv_files:
        print(f"\n📊 Analyzing: {csv_file}")
        analysis = analyze_csv(csv_file)
        all_analyses.append(analysis)
        
        if 'error' in analysis:
            print(f"❌ Error: {analysis['error']}")
        else:
            print(f"✅ Rows: {analysis['total_rows']}")
            print(f"✅ Columns: {', '.join(analysis['columns'])}")
            print(f"✅ Image column: {analysis['image_column']}")
            print(f"✅ Label column: {analysis['label_column']}")
            print(f"✅ Unique labels: {analysis['unique_labels']}")
            print(f"✅ Valid images: {analysis['valid_images']}/{analysis['total_images']} ({analysis['image_ratio']:.1%})")
            
            if analysis['label_counts']:
                print("📋 Label distribution:")
                for label, count in list(analysis['label_counts'].items())[:5]:  # Show first 5
                    print(f"   {label}: {count}")
                if len(analysis['label_counts']) > 5:
                    print(f"   ... and {len(analysis['label_counts']) - 5} more labels")
    
    # Save analysis report
    report_path = os.path.join(args.output_dir, 'dataset_analysis.json')
    with open(report_path, 'w') as f:
        json.dump(all_analyses, f, indent=2)
    
    print(f"\n📄 Analysis report saved to: {report_path}")
    
    # Create training configuration if requested
    if args.create_config:
        print("\n⚙️ Creating training configuration...")
        config = create_training_config(args.csv_files, args.output_dir, args.base_dir)
    
    # Generate training commands if requested
    if args.generate_commands:
        print("\n🚀 Generating training commands...")
        generate_training_commands(args.csv_files, args.output_dir)
    
    # Summary
    print("\n" + "=" * 60)
    print("📋 SUMMARY")
    print("=" * 60)
    
    total_samples = sum(a.get('total_rows', 0) for a in all_analyses if 'error' not in a)
    total_labels = len(set().union(*[set(a.get('label_counts', {}).keys()) for a in all_analyses if 'error' not in a]))
    total_valid_images = sum(a.get('valid_images', 0) for a in all_analyses if 'error' not in a)
    
    print(f"📁 Total CSV files: {len(args.csv_files)}")
    print(f"📊 Total samples: {total_samples:,}")
    print(f"🏷️ Total unique labels: {total_labels}")
    print(f"🖼️ Total valid images: {total_valid_images:,}")
    
    if total_valid_images > 0:
        print(f"\n🎯 Ready for training! Use the generated commands to start training.")
        print(f"💡 Tip: Start with a smaller model (resnet18) and fewer epochs to test your setup.")


if __name__ == '__main__':
    main()

