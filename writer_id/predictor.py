"""Satu-satunya pintu masuk yang perlu dipanggil oleh aplikasi Streamlit.

    from writer_id import get_predictor
    result = get_predictor().predict(uploaded_file)
"""
from __future__ import annotations

import json
import warnings
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from . import config
from .preprocessing import ImageSource, cnn_input, glcm_features


class ArtifactMissingError(FileNotFoundError):
    """Artefak model belum ada di folder saved_models/."""


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class WriterPredictor:
    """Prediksi ID penulis dari gambar tulisan tangan."""

    def __init__(self, model_name: str | None = None, model_dir: str | Path | None = None):
        self.model_dir = Path(model_dir) if model_dir else config.MODEL_DIR
        self.meta = self._load_meta()
        self.model_name = model_name or self.meta.get("best_model", config.DEFAULT_MODEL)
        if self.model_name not in config.MODELS:
            raise ValueError(f"model_name harus salah satu dari {list(config.MODELS)}")
        self.spec = config.MODELS[self.model_name]

        self.label_encoder = self._load(config.FILES["label_encoder"])
        self.classes: list[str] = [str(c) for c in self.label_encoder.classes_]
        self.scaler = None
        self.probability_calibrated = True

        if self.spec["kind"] == "glcm":
            self.model = self._load(self.spec["file"])
            if self.spec["use_scaler"]:
                self.scaler = self._load(config.FILES["scaler"])
            if not hasattr(self.model, "predict_proba") or (
                hasattr(self.model, "probability") and not self.model.probability
            ):
                                                                                           
                self.probability_calibrated = False
        else:
            path = self._path(self.spec["file"])
            try:
                import tensorflow as tf
            except ImportError as e:
                raise ImportError(f"Model '{self.model_name}' butuh tensorflow: "
                                  "pakai Python 3.10-3.12 dan pip install -r requirements.txt") from e
            self.model = tf.keras.models.load_model(path, compile=False)

                                                                                
    def _path(self, filename: str) -> Path:
        p = self.model_dir / filename
        if not p.exists():
            raise ArtifactMissingError(
                f"'{p}' tidak ditemukan. Jalankan scripts/export_from_notebook.py di Colab "
                f"atau scripts/train_export.py secara lokal, lalu taruh hasilnya di {self.model_dir}."
            )
        return p

    def _load(self, filename: str):
        return joblib.load(self._path(filename))

    def _load_meta(self) -> dict:
        p = self.model_dir / config.FILES["config"]
        if not p.exists():
            return {}
        meta = json.loads(p.read_text(encoding="utf-8"))
        saved = meta.get("preprocessing", {}).get("glcm", {})
        if saved and (tuple(saved.get("resize_shape_hw", ())) != config.GLCM_SHAPE
                      or tuple(saved.get("props", ())) != config.GLCM_PROPS):
            warnings.warn("model_config.json tidak cocok dengan writer_id/config.py: "
                          "preprocessing berbeda dari saat training!")
        try:
            import sklearn
            trained = meta.get("versions", {}).get("scikit-learn")
            if trained and trained != sklearn.__version__:
                warnings.warn(f"Model dilatih dengan scikit-learn {trained}, terpasang "
                              f"{sklearn.__version__}. Samakan versi di requirements.txt.")
        except ImportError:
            pass
        return meta

                                                                               
    @property
    def display_name(self) -> str:
        return self.spec["display_name"]

    def predict_proba(self, image: ImageSource) -> tuple[int, np.ndarray]:
        """Kembalikan (indeks kelas prediksi, vektor probabilitas panjang n_kelas)."""
        if self.spec["kind"] == "glcm":
            x = glcm_features(image)[None, :]
            if self.scaler is not None:
                x = self.scaler.transform(x)
            if self.probability_calibrated:
                proba = self.model.predict_proba(x)[0]
            else:
                proba = _softmax(self.model.decision_function(x))[0]
                                                          
            full = np.zeros(len(self.classes))
            full[self.model.classes_.astype(int)] = proba
                                                                               
                                                                                              
                                                         
            return int(self.model.predict(x)[0]), full
        x = cnn_input(image, self.spec["preprocess"])
        proba = np.asarray(self.model.predict(x, verbose=0)[0], dtype=float)
        return int(np.argmax(proba)), proba

    def predict(self, image: ImageSource, top_k: int = 5) -> dict:
        """Hasil prediksi untuk app.py."""
        idx, proba = self.predict_proba(image)
        order = [int(i) for i in np.argsort(proba)[::-1]]
        order = [idx] + [i for i in order if i != idx]                                           
        return {
            "label": self.classes[idx],
            "class_index": idx,
            "confidence": float(proba[idx]),
            "top_k": [{"label": self.classes[i], "probability": float(proba[i])}
                      for i in order[:top_k]],
            "probabilities": {c: float(p) for c, p in zip(self.classes, proba)},
            "model": self.model_name,
            "model_display_name": self.display_name,
            "probability_calibrated": self.probability_calibrated,
        }


                                                                                 
def available_models(model_dir: str | Path | None = None) -> list[str]:
    """Model yang file-nya sudah ada di saved_models/ (untuk dropdown pilihan model)."""
    d = Path(model_dir) if model_dir else config.MODEL_DIR
    if not (d / config.FILES["label_encoder"]).exists():
        return []
    out = []
    for name, spec in config.MODELS.items():
        needed = [spec["file"]] + ([config.FILES["scaler"]] if spec.get("use_scaler") else [])
        if all((d / f).exists() for f in needed):
            out.append(name)
    return out


def best_model_name(model_dir: str | Path | None = None) -> str:
    """Nama model terbaik menurut notebook ("best_model" di model_config.json)."""
    p = (Path(model_dir) if model_dir else config.MODEL_DIR) / config.FILES["config"]
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8")).get("best_model", config.DEFAULT_MODEL)
    return config.DEFAULT_MODEL


@lru_cache(maxsize=None)
def get_predictor(model_name: str | None = None, model_dir: str | None = None) -> WriterPredictor:
    """Predictor ter-cache (model hanya dimuat sekali per proses, aman untuk rerun Streamlit)."""
    return WriterPredictor(model_name=model_name, model_dir=model_dir)


def load_summary(model_dir: str | Path | None = None):
    """Tabel perbandingan model (summary.csv dari notebook) sebagai pandas.DataFrame, atau None."""
    p = (Path(model_dir) if model_dir else config.MODEL_DIR) / config.FILES["summary"]
    if not p.exists():
        return None
    import pandas as pd
    return pd.read_csv(p, index_col=0)
