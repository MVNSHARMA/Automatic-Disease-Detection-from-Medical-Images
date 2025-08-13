# 🚀 Complete Workflow Guide: Train and Predict with Your Datasets

This guide shows you the **complete workflow** from uploading your CSV datasets to getting accurate predictions based on your trained models.

## 🎯 **What You'll Accomplish**

1. ✅ **Upload your CSV datasets** through the web interface
2. ✅ **Train models** on your specific data
3. ✅ **Automatic model selection** - system uses your best trained model
4. ✅ **Accurate predictions** based on your trained models
5. ✅ **Real-time model status** and information

## 📋 **Step-by-Step Complete Workflow**

### **Step 1: Prepare Your CSV Dataset**

Your CSV should have this structure:
```csv
image,label
/path/to/image1.jpg,COVID-19
/path/to/image2.jpg,Normal
/path/to/image3.jpg,Pneumonia
```

**Supported column names:**
- **Image columns**: `image`, `image_path`, `filepath`, `path`, `file`, `img`, `imagefile`, `filename`
- **Label columns**: `label`, `class`, `target`, `disease`, `label_name`, `prognosis`, `case title`, `case_title`, `title`, `category`

### **Step 2: Upload Your Dataset**

1. Go to `http://localhost:5173/datasets`
2. Click "Choose File" and select your CSV
3. The system will automatically analyze your dataset
4. You'll see details like row count, columns, and label distribution

### **Step 3: Train Your Model**

#### **Option A: Web Interface (Recommended)**
1. Select the datasets you want to use
2. Configure training parameters:
   - **Epochs**: 15-20 (start with fewer to test)
   - **Batch Size**: 16-32
   - **Model**: ResNet18 (fast), ResNet50 (accurate), EfficientNet (best)
3. Click "Start Training"

#### **Option B: Command Line**
```bash
cd backend
source .venv/bin/activate

# Train on your dataset
python -m app.multi_train \
  --train_csvs path/to/your_dataset.csv \
  --epochs 15 \
  --batch_size 16 \
  --model resnet18
```

### **Step 4: Automatic Model Selection**

✅ **The system automatically:**
- Finds your trained models
- Selects the best one (newest, most classes)
- Uses it for all predictions
- Shows model information in results

### **Step 5: Get Predictions Based on Your Data**

1. Go to the main page (`http://localhost:5173`)
2. Upload an image
3. Get predictions using **YOUR trained model**
4. See model information in the results

## 🔧 **How the System Works Now**

### **Before (Old System)**
- ❌ Used pre-trained model with generic classes
- ❌ Predictions not based on your data
- ❌ No way to use your datasets

### **After (New System)**
- ✅ **Automatically finds your trained models**
- ✅ **Uses your specific classes and data**
- ✅ **Shows which model is being used**
- ✅ **Real-time model status and reloading**

## 📊 **Model Status Dashboard**

The new **Model Status** section shows:
- **Current Active Model**: Which model is being used
- **Available Models**: All your trained models
- **Model Information**: Architecture, training date, classes
- **Reload Button**: Update model after training

## 🎯 **Example Workflow**

### **1. Upload Dataset**
```
CSV File: medical_images.csv
Rows: 1,000
Classes: COVID-19, Normal, Pneumonia, Tuberculosis
Status: ✅ Ready
```

### **2. Train Model**
```
Model: ResNet18
Epochs: 15
Batch Size: 16
Training Time: ~10 minutes
Result: Model saved as "resnet18_model.pt"
```

### **3. Automatic Model Selection**
```
System detects: resnet18_model.pt
Automatically loads: Your trained model
Classes available: COVID-19, Normal, Pneumonia, Tuberculosis
```

### **4. Get Predictions**
```
Upload image → System uses YOUR model → Accurate prediction
Result shows: "Trained model: resnet18" 
```

## 🚀 **Quick Start Commands**

### **Test the System**
```bash
cd backend
source .venv/bin/activate

# Create sample dataset
python test_training.py

# Train on sample (replace with your real CSV)
python -m app.multi_train \
  --train_csvs sample_dataset/sample_dataset.csv \
  --epochs 2 \
  --batch_size 4
```

### **Train on Your Real Data**
```bash
# Single dataset
python -m app.multi_train \
  --train_csvs your_dataset.csv \
  --epochs 20 \
  --batch_size 16

# Multiple datasets
python -m app.multi_train \
  --train_csvs dataset1.csv dataset2.csv \
  --epochs 25 \
  --batch_size 32 \
  --model resnet50
```

## 🔍 **Monitor Your System**

### **Check Model Status**
```bash
curl http://localhost:8000/api/model/status
```

### **Reload Model After Training**
```bash
curl -X POST http://localhost:8000/api/model/reload
```

### **View Available Models**
- Go to `http://localhost:5173` and see the Model Status section
- Shows current model and all available trained models

## 🎉 **What You Get**

### **✅ Complete Control**
- Train models on your specific data
- Use your own disease classes
- Control training parameters

### **✅ Automatic Management**
- System finds your best models
- Automatic model selection
- Real-time status updates

### **✅ Professional Results**
- Predictions based on your data
- Model information in results
- Confidence scores from your models

### **✅ Easy Management**
- Web interface for everything
- Command-line tools for power users
- Automatic model reloading

## 🚨 **Important Notes**

1. **Image Paths**: Ensure your CSV has correct image paths
2. **Model Reloading**: After training, the system automatically uses your new model
3. **Best Model**: System selects the newest model with most classes
4. **Fallback**: If no trained models exist, uses default model

## 🌟 **You're Now Ready!**

Your system now:
- ✅ **Trains on your datasets**
- ✅ **Uses your trained models**
- ✅ **Gives accurate predictions**
- ✅ **Shows model information**
- ✅ **Manages everything automatically**

**Next step**: Upload your CSV datasets and start training! The system will handle everything else and automatically use your trained models for predictions.

## 📞 **Need Help?**

1. **Check Model Status**: See which model is active
2. **View Training Logs**: Monitor training progress
3. **Reload Models**: Update after training
4. **API Documentation**: `http://localhost:8000/docs`

**Happy training and predicting! 🎊**
