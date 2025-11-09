from PIL import Image
import numpy as np

def preprocess_image(image: Image.Image):
    """Redimensiona e achata a imagem para o modelo"""
    image = image.resize((64, 64))
    arr = np.array(image).astype(np.float32) / 255.0
    return arr.flatten().reshape(1, -1)
