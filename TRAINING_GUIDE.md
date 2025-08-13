# 🚀 Training Guide: Disease Detection Model with CSV Datasets

This guide will help you upload your CSV datasets and train the disease detection model.

## 📋 Prerequisites

- Python 3.8+ with PyTorch installed
- CSV files containing image paths and labels
- Images referenced in the CSV files

## 🗂️ CSV File Format

Your CSV files should have at least two columns:
- **Image column**: Paths to image files (absolute or relative)
- **Label column**: Disease/class labels

### Supported Column Names

The system automatically detects these column names:

**Image columns:**
- `image`, `image_path`, `filepath`, `path`, `file`, `img`, `imagefile`, `filename`

**Label columns:**
- `label`, `class`, `target`, `disease`, `label_name`, `prognosis`, `case title`, `case_title`, `title`, `category`

### Example CSV Structure

```csv
image,label
/path/to/image1.jpg,COVID-19
/path/to/image2.jpg,Normal
/path/to/image3.jpg,Pneumonia
```

## 🎯 Step-by-Step Training Process

### 1. Upload Your CSV Datasets

1. Navigate to the **Datasets** page in the web interface
2. Click "Choose File" and select your CSV file
3. The system will automatically analyze your dataset
4. Repeat for all your CSV files

### 2. Analyze Your Datasets

Use the command-line tool to get detailed insights:

```bash
cd backend
python -m app.prepare_datasets --csv_files path/to/dataset1.csv path/to/dataset2.csv --create_config --generate_commands
```

This will:
- Analyze each CSV file
- Create a training configuration
- Generate training commands
- Save everything to `./dataset_prep/`

### 3. Start Training

#### Option A: Web Interface
1. Select the datasets you want to use
2. Configure training parameters
3. Click "Start Training"

#### Option B: Command Line
```bash
cd backend

# Single dataset training
python -m app.multi_train --train_csvs path/to/dataset.csv --epochs 10 --batch_size 16

# Multi-dataset training (recommended)
python -m app.multi_train --train_csvs path/to/dataset1.csv path/to/dataset2.csv --epochs 15 --batch_size 16 --model resnet50

# With custom parameters
python -m app.multi_train \
  --train_csvs path/to/dataset1.csv path/to/dataset2.csv \
  --epochs 20 \
  --batch_size 32 \
  --learning_rate 0.001 \
  --image_size 224 \
  --model efficientnet_b0
```

## ⚙️ Training Parameters

| Parameter | Default | Range | Description |
|-----------|---------|-------|-------------|
| `--epochs` | 15 | 1-100 | Number of training epochs |
| `--batch_size` | 16 | 1-64 | Batch size for training |
| `--learning_rate` | 0.001 | 0.0001+ | Learning rate |
| `--image_size` | 224 | 64-512 | Input image size |
| `--model` | resnet18 | resnet18, resnet50, efficientnet_b0 | Model architecture |

## 🏗️ Available Models

### ResNet18 (Default)
- **Pros**: Fast training, good performance, small size
- **Cons**: Lower accuracy than larger models
- **Best for**: Quick experiments, limited compute

### ResNet50
- **Pros**: Better accuracy, proven architecture
- **Cons**: Slower training, larger model
- **Best for**: Production models, high accuracy needs

### EfficientNet-B0
- **Pros**: State-of-the-art efficiency, good accuracy
- **Cons**: Newer architecture, may need tuning
- **Best for**: Best accuracy/speed trade-off

## 📊 Training Progress

During training, you'll see:
- Epoch progress
- Training loss and accuracy
- Validation loss and accuracy
- Learning rate changes
- Best model saves

## 💾 Model Outputs

Trained models are saved to `model/weights/`:
- `{model_name}_model.pt`: PyTorch model weights
- `{model_name}_labels.json`: Class labels and metadata

## 🔧 Troubleshooting

### Common Issues

**"Image not found" errors:**
- Check image paths in CSV files
- Ensure images exist at specified locations
- Use absolute paths or correct relative paths

**Memory errors:**
- Reduce batch size
- Use smaller image size
- Use CPU instead of GPU

**Poor training performance:**
- Check label distribution (should be balanced)
- Increase epochs
- Adjust learning rate
- Use data augmentation

### Performance Tips

1. **Start small**: Begin with ResNet18 and fewer epochs
2. **Monitor validation**: Watch for overfitting
3. **Data quality**: Ensure clean, well-labeled data
4. **Augmentation**: Use built-in data augmentation
5. **Regularization**: Adjust learning rate and batch size

## 📈 Advanced Features

### Multi-Dataset Training
Combine multiple CSV files for better model performance:
```bash
python -m app.multi_train \
  --train_csvs dataset1.csv dataset2.csv dataset3.csv \
  --epochs 20 \
  --model resnet50
```

### Custom Base Directory
If your CSV has relative paths:
```bash
python -m app.multi_train \
  --train_csvs dataset.csv \
  --base_dir /path/to/images \
  --epochs 15
```

### Validation Split
Automatically split training data for validation:
```bash
python -m app.multi_train \
  --train_csvs dataset.csv \
  --test_split 0.3 \
  --epochs 15
```

## 🎯 Best Practices

1. **Data Preparation**
   - Clean and validate your CSV files
   - Ensure balanced class distribution
   - Use consistent image formats (JPG/PNG)

2. **Training Strategy**
   - Start with small models and datasets
   - Gradually increase complexity
   - Monitor for overfitting

3. **Model Selection**
   - ResNet18: Quick experiments
   - ResNet50: Production models
   - EfficientNet: Best performance

4. **Hyperparameter Tuning**
   - Learning rate: 0.001 to 0.0001
   - Batch size: 16 to 32
   - Epochs: 10 to 50

## 📞 Support

If you encounter issues:
1. Check the console output for error messages
2. Verify CSV format and image paths
3. Ensure all dependencies are installed
4. Check the training logs in the console

## 🚀 Next Steps

After training:
1. Test your model with new images
2. Fine-tune hyperparameters if needed
3. Export the model for production use
4. Monitor model performance over time

Happy training! 🎉

