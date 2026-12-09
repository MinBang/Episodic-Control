"""Image helpers (original author: frankhe)."""
import numpy as np
from PIL import Image


def rgb2gray(rgb):
    return np.dot(rgb[..., :3], [0.299, 0.587, 0.114])


def resize(image, size, resample=Image.BILINEAR):
    """Resize a uint8 image to size = (width, height); bilinear by default
    (same as the scipy.misc.imresize the original code used)."""
    width, height = size
    img = Image.fromarray(np.asarray(image, dtype=np.uint8))
    return np.asarray(img.resize((int(width), int(height)), resample))
