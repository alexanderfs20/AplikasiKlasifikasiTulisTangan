"""Paket inferensi identifikasi penulis tulisan tangan (Kelompok 17).

Tidak bergantung pada Streamlit. Aplikasi apa pun cukup:

    from writer_id import get_predictor
    hasil = get_predictor().predict(gambar)   # gambar: path / bytes / UploadedFile / PIL / ndarray
"""
from . import config
from .predictor import (
    ArtifactMissingError,
    WriterPredictor,
    available_models,
    best_model_name,
    get_predictor,
    load_summary,
)
from .preprocessing import glcm_features, glcm_image, load_array

__all__ = [
    "config",
    "ArtifactMissingError",
    "WriterPredictor",
    "available_models",
    "best_model_name",
    "get_predictor",
    "load_summary",
    "glcm_features",
    "glcm_image",
    "load_array",
]
