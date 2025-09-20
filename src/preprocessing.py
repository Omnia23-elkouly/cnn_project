import numpy as np
from PIL import Image
from tensorflow.keras.utils import to_categorical

def preprocess_pil(pil_image):
    """Preprocess PIL image for model prediction"""
    img = pil_image.resize((32, 32))
    img_array = np.array(img).astype("float32") / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def preprocess_path(image_path):
    """Preprocess image from path for model prediction"""
    img = Image.open(image_path).convert("RGB")
    return preprocess_pil(img)
