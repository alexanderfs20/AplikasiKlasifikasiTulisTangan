"""Preprocessing yang identik dengan notebook.

Semua fungsi menerima `source` dalam bentuk apa pun yang lazim di Streamlit:
- path (str / pathlib.Path)
- bytes / bytearray
- file-like (mis. `st.file_uploader(...)` -> UploadedFile, io.BytesIO)
- PIL.Image.Image
- numpy.ndarray (uint8, HxW / HxWx3 / HxWx4, urutan RGB)
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Union

import numpy as np
from PIL import Image
from skimage.color import rgb2gray, rgba2rgb
from skimage.feature import graycomatrix, graycoprops
from skimage.transform import resize
from skimage.util import img_as_ubyte

from . import config

ImageSource = Union[str, Path, bytes, bytearray, Image.Image, np.ndarray, Any]


                                                                                 
def read_bytes(source: ImageSource) -> bytes | None:
    """Ambil byte mentah file gambar jika source berupa file/bytes; None untuk PIL/ndarray."""
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    if hasattr(source, "getvalue"):                                           
        return source.getvalue()
    if hasattr(source, "read"):                                 
        if hasattr(source, "seek"):
            source.seek(0)
        return source.read()
    return None


def _pil_to_array(img: Image.Image) -> np.ndarray:
    """Konversi PIL -> ndarray seperti plugin imageio/pillow yang dipakai skimage.io.imread."""
    if img.mode == "P":
        img = img.convert("RGBA" if "transparency" in img.info else "RGB")
    elif img.mode == "LA":
        img = img.convert("RGBA")
    elif img.mode in ("I", "I;16", "F", "1"):
        img = img.convert("L")
    elif img.mode not in ("L", "RGB", "RGBA"):
        img = img.convert("RGB")                                
    return np.asarray(img)


def load_array(source: ImageSource) -> np.ndarray:
    """Baca gambar menjadi ndarray mentah (uint8), setara `skimage.io.imread(path)`."""
    if isinstance(source, np.ndarray):
        return source
    if isinstance(source, Image.Image):
        return _pil_to_array(source)
    data = read_bytes(source)
    if data is None:
        raise TypeError(f"Tipe input gambar tidak didukung: {type(source)!r}")
    with Image.open(io.BytesIO(data)) as img:
        img.load()
        return _pil_to_array(img)


def to_gray(arr: np.ndarray) -> np.ndarray:
    """Logika `as_gray=True` milik skimage.io.imread (notebook sel [16])."""
    if arr.ndim > 2:
        if arr.shape[-1] not in (3, 4) and arr.shape[-3] in (3, 4):                  
            arr = np.moveaxis(arr, -3, -1)
        if arr.shape[2] == 4:
            arr = rgba2rgb(arr)                                             
        arr = rgb2gray(arr)
    return arr


                                                                                   
def glcm_image(source: ImageSource) -> np.ndarray:
    """Gambar grayscale uint8 ukuran (64, 768) yang menjadi input GLCM. Berguna untuk preview."""
    gray = to_gray(load_array(source))
    return img_as_ubyte(resize(gray, config.GLCM_SHAPE, anti_aliasing=True))


def glcm_features(source: ImageSource) -> np.ndarray:
    """Vektor fitur 72-dim, identik dengan `glcm_features(path)` di notebook sel [16]."""
    img = glcm_image(source)
    glcm = graycomatrix(
        img,
        distances=list(config.GLCM_DISTANCES),
        angles=list(config.GLCM_ANGLES),
        levels=config.GLCM_LEVELS,
        symmetric=True,
        normed=True,
    )
    return np.concatenate([graycoprops(glcm, p).ravel() for p in config.GLCM_PROPS])


                                                                                     
def cnn_input(source: ImageSource, preprocess: str) -> np.ndarray:
    """Tensor (1, 64, 768, 3) siap masuk model Keras, identik dengan `load_img` + preprocess sel [22].

    Butuh tensorflow (diimpor lazy supaya deployment SVM tidak butuh TF).
    """
    import tensorflow as tf

    data = read_bytes(source)
    if data is not None:
        img = tf.io.decode_image(data, channels=3, expand_animations=False)
    else:
        arr = load_array(source)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        img = tf.convert_to_tensor(arr[..., :3])
    img = tf.image.resize(img, config.CNN_IMG_SIZE, antialias=True)

    if preprocess == "mobilenet_v2":
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    elif preprocess == "resnet50":
        from tensorflow.keras.applications.resnet50 import preprocess_input
    else:
        raise ValueError(f"preprocess tidak dikenal: {preprocess}")
    return preprocess_input(img)[tf.newaxis, ...].numpy()
