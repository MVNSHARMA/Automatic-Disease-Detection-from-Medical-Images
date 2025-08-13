import os
import uuid
from typing import Tuple

import numpy as np
from fastapi import UploadFile
from PIL import Image

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


async def save_upload_to_disk(file: UploadFile, upload_dir: str) -> Tuple[str, str]:
    ext = file.filename.rsplit(".", 1)[1].lower()
    new_name = f"{uuid.uuid4().hex}.{ext}"
    abs_path = os.path.join(upload_dir, new_name)
    # Save asynchronously by reading file bytes
    with open(abs_path, "wb") as f:
        data = await file.read()
        f.write(data)
    # Return absolute path and relative URL path for static serving
    rel_url = f"/uploads/{new_name}"
    return abs_path, rel_url


def preprocess_image(image_rgb: Image.Image, target_size: int = 224) -> np.ndarray:
    # Resize and center-crop to square
    image = image_rgb.copy()
    image = image.resize((target_size, target_size))
    # Convert to normalized numpy array [0,1]
    arr = np.asarray(image).astype("float32") / 255.0
    # HWC -> CHW
    arr = np.transpose(arr, (2, 0, 1))
    return arr 