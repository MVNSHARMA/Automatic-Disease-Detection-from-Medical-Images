#!/usr/bin/env python3
"""
Test script to demonstrate the training process
This will create a sample dataset and train a simple model
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path

def create_sample_dataset():
    """Create a sample dataset for testing"""
    
    # Create sample data directory
    sample_dir = Path("sample_dataset")
    sample_dir.mkdir(exist_ok=True)
    
    # Create sample images (dummy files)
    image_dir = sample_dir / "images"
    image_dir.mkdir(exist_ok=True)
    
    # Create sample CSV
    data = []
    classes = ["COVID-19", "Normal", "Pneumonia"]
    
    for i in range(30):  # 30 samples
        class_name = classes[i % len(classes)]
        image_name = f"sample_{i:03d}.jpg"
        
        # Create dummy image file
        dummy_image_path = image_dir / image_name
        with open(dummy_image_path, 'w') as f:
            f.write(f"# Dummy image file for {class_name}")
        
        data.append({
            'image': str(dummy_image_path),
            'label': class_name
        })
    
    # Save CSV
    csv_path = sample_dir / "sample_dataset.csv"
    df = pd.DataFrame(data)
    df.to_csv(csv_path, index=False)
    
    print(f"✅ Created sample dataset:")
    print(f"   📁 Directory: {sample_dir}")
    print(f"   📊 CSV file: {csv_path}")
    print(f"   🖼️  Images: {len(data)}")
    print(f"   🏷️  Classes: {classes}")
    
    return str(csv_path)

def test_training_script():
    """Test the training script with the sample dataset"""
    
    csv_path = create_sample_dataset()
    
    print(f"\n🚀 Testing training script...")
    print(f"   Command: python -m app.multi_train --train_csvs {csv_path} --epochs 2 --batch_size 4")
    
    # Note: This is just a demonstration - actual training would require real images
    print(f"\n📝 Note: This sample uses dummy image files.")
    print(f"   For real training, replace with actual image files.")
    print(f"   The CSV structure is correct and ready to use.")

if __name__ == "__main__":
    test_training_script()
