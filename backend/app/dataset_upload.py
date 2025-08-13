import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Create datasets directory
DATASETS_DIR = os.path.join(os.path.dirname(__file__), "..", "datasets")
os.makedirs(DATASETS_DIR, exist_ok=True)

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


class DatasetInfo(BaseModel):
    id: str
    name: str
    filename: str
    size: int
    upload_date: str
    status: str
    rows: Optional[int] = None
    columns: Optional[List[str]] = None
    labels: Optional[int] = None


class TrainingConfig(BaseModel):
    train_csvs: List[str]
    epochs: int = 15
    batch_size: int = 16
    learning_rate: float = 1e-3
    image_size: int = 224
    model: str = "resnet18"
    base_dir: Optional[str] = None


@router.post("/upload", response_model=DatasetInfo)
async def upload_dataset(
    file: UploadFile = File(...),
    name: Optional[str] = Form(None)
):
    """Upload a CSV dataset file"""
    
    if not file.filename or not file.filename.lower().endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are allowed")
    
    # Generate unique ID for the dataset
    dataset_id = str(uuid.uuid4())
    
    # Create dataset directory
    dataset_dir = os.path.join(DATASETS_DIR, dataset_id)
    os.makedirs(dataset_dir, exist_ok=True)
    
    # Save uploaded file
    file_path = os.path.join(dataset_dir, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    # Get file info
    file_size = os.path.getsize(file_path)
    upload_date = datetime.now().isoformat()
    
    # Try to analyze the CSV
    try:
        import pandas as pd
        df = pd.read_csv(file_path)
        rows = len(df)
        columns = list(df.columns)
        
        # Try to detect label column
        label_col = None
        for col in columns:
            col_lower = col.lower()
            if any(keyword in col_lower for keyword in ['label', 'class', 'target', 'disease']):
                label_col = col
                break
        
        if label_col:
            labels = df[label_col].nunique()
        else:
            labels = None
            
        status = "ready"
    except Exception as e:
        rows = None
        columns = None
        labels = None
        status = f"error: {str(e)}"
    
    dataset_info = DatasetInfo(
        id=dataset_id,
        name=name or file.filename,
        filename=file.filename,
        size=file_size,
        upload_date=upload_date,
        status=status,
        rows=rows,
        columns=columns,
        labels=labels
    )
    
    # Save dataset info
    info_path = os.path.join(dataset_dir, "info.json")
    with open(info_path, "w") as f:
        f.write(dataset_info.model_dump_json(indent=2))
    
    return dataset_info


@router.get("/", response_model=List[DatasetInfo])
async def list_datasets():
    """List all uploaded datasets"""
    datasets = []
    
    for dataset_dir in os.listdir(DATASETS_DIR):
        dataset_path = os.path.join(DATASETS_DIR, dataset_dir)
        if os.path.isdir(dataset_path):
            info_path = os.path.join(dataset_path, "info.json")
            if os.path.exists(info_path):
                try:
                    with open(info_path, "r") as f:
                        import json
                        info = json.load(f)
                        datasets.append(DatasetInfo(**info))
                except Exception:
                    continue
    
    return sorted(datasets, key=lambda x: x.upload_date, reverse=True)


@router.get("/{dataset_id}", response_model=DatasetInfo)
async def get_dataset(dataset_id: str):
    """Get information about a specific dataset"""
    dataset_path = os.path.join(DATASETS_DIR, dataset_id)
    if not os.path.exists(dataset_path):
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    info_path = os.path.join(dataset_path, "info.json")
    if not os.path.exists(info_path):
        raise HTTPException(status_code=404, detail="Dataset info not found")
    
    try:
        with open(info_path, "r") as f:
            import json
            info = json.load(f)
            return DatasetInfo(**info)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading dataset info: {str(e)}")


@router.delete("/{dataset_id}")
async def delete_dataset(dataset_id: str):
    """Delete a dataset"""
    dataset_path = os.path.join(DATASETS_DIR, dataset_id)
    if not os.path.exists(dataset_path):
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    try:
        shutil.rmtree(dataset_path)
        return {"message": "Dataset deleted successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error deleting dataset: {str(e)}")


@router.post("/analyze")
async def analyze_datasets(csv_files: List[str]):
    """Analyze multiple CSV files for training"""
    try:
        from .prepare_datasets import analyze_csv
        
        analyses = []
        for csv_file in csv_files:
            if os.path.exists(csv_file):
                analysis = analyze_csv(csv_file)
                analyses.append(analysis)
            else:
                analyses.append({
                    'file': csv_file,
                    'error': 'File not found'
                })
        
        return {"analyses": analyses}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error analyzing datasets: {str(e)}")


@router.post("/train")
async def start_training(config: TrainingConfig):
    """Start training with the specified configuration"""
    try:
        # Resolve CSV file paths from dataset IDs or filenames
        resolved_csv_files = []
        for csv_file in config.train_csvs:
            # Check if it's a dataset ID (UUID format)
            if len(csv_file) == 36 and '-' in csv_file:  # UUID format
                dataset_path = os.path.join(DATASETS_DIR, csv_file)
                if not os.path.exists(dataset_path):
                    raise HTTPException(status_code=400, detail=f"Dataset not found: {csv_file}")
                
                # Find the CSV file in the dataset directory
                csv_files = [f for f in os.listdir(dataset_path) if f.endswith('.csv')]
                if not csv_files:
                    raise HTTPException(status_code=400, detail=f"No CSV file found in dataset: {csv_file}")
                
                resolved_path = os.path.join(dataset_path, csv_files[0])
                resolved_csv_files.append(resolved_path)
            else:
                # Check if it's a direct file path
                if os.path.exists(csv_file):
                    resolved_csv_files.append(csv_file)
                else:
                    raise HTTPException(status_code=400, detail=f"CSV file not found: {csv_file}")
        
        # Start training process (this would typically be done in background)
        # For now, we'll just return the configuration
        return {
            "message": "Training configuration validated",
            "config": config,
            "resolved_csv_files": resolved_csv_files,
            "training_command": f"python -m app.multi_train --train_csvs {' '.join(resolved_csv_files)} --epochs {config.epochs} --batch_size {config.batch_size} --model {config.model}"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error starting training: {str(e)}")


@router.get("/download/{dataset_id}")
async def download_dataset(dataset_id: str):
    """Download a dataset file"""
    dataset_path = os.path.join(DATASETS_DIR, dataset_id)
    if not os.path.exists(dataset_path):
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    # Find the CSV file in the dataset directory
    csv_files = [f for f in os.listdir(dataset_path) if f.endswith('.csv')]
    if not csv_files:
        raise HTTPException(status_code=404, detail="No CSV file found in dataset")
    
    csv_file = csv_files[0]
    csv_path = os.path.join(dataset_path, csv_file)
    
    # Return file content
    with open(csv_path, "rb") as f:
        content = f.read()
    
    from fastapi.responses import Response
    return Response(
        content=content,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={csv_file}"}
    )

