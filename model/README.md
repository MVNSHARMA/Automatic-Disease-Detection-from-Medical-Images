# Pluggable Pre-trained Model

This project ships with a lightweight placeholder model so students can run it without heavy ML dependencies. To integrate a real pre-trained model:

1. Place your model weights under `model/weights/` (create the folder if it does not exist). Examples:
   - PyTorch: `model/weights/model.pth`
   - TensorFlow/Keras: `model/weights/model.h5`

2. Edit `backend/app/model.py`:
   - Implement `load_model()` to load your model/weights.
   - Implement `predict_image(model, x)` to run inference on a preprocessed image array `x` (shape CHW, size 224x224 in [0,1]). Return a `PredictionResult` with label, confidence (0..1), description, and measures.

3. Update `backend/app/disease_info.json` with your class names as keys and fill in descriptions/measures.

4. Restart the backend.

Tips:
- Keep preprocessing consistent between training and inference.
- If using CUDA, guard GPU use with a CPU fallback for portability. 

# Training Your Own Model

This project can fine-tune a ResNet18 on your own dataset using `training.csv` and `testing.csv`.

## CSV format

Both CSVs must have the following columns:
- `image` or `image_path`: absolute or project-relative path to the image file
- `label`: class name (string)

Example `training.csv`:
```
image,label
/absolute/path/to/data/img_001.jpg,pneumonia
/absolute/path/to/data/img_002.jpg,normal
...
```

## Train

Run from the backend folder (virtualenv recommended):
```
cd backend
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m app.train --train_csv /path/to/training.csv --test_csv /path/to/testing.csv --epochs 5 --batch_size 16 --lr 1e-3
```

Artifacts are saved to `model/weights/`:
- `model.pt`: model weights
- `labels.json`: ordered list of class names

The backend automatically loads these weights if present. If weights are missing or invalid, it falls back to a mock model.

## Tips
- Ensure image paths in CSV are valid and readable.
- Balance classes where possible; adjust learning rate and epochs as needed.
- For larger datasets, consider increasing `epochs` and using GPU (CUDA) if available. 