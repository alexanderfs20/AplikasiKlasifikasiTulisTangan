"""Konstanta yang WAJIB sama dengan notebook `KlasifikasiDataCitra_Kel14.ipynb`.

Jangan ubah nilai di sini tanpa melatih ulang model. Setiap nilai diberi
referensi sel notebook asalnya.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

                                                                                
PROJECT_ROOT = Path(__file__).resolve().parent.parent
                                                                             
MODEL_DIR = Path(os.environ.get("WRITER_ID_MODEL_DIR", PROJECT_ROOT / "saved_models"))

                                            
FILES = {
    "knn": "knn.joblib",
    "decision_tree": "decision_tree.joblib",
    "svm": "svm.joblib",
    "scaler": "scaler.joblib",
    "random_forest": "random_forest.joblib",
    "label_encoder": "label_encoder.joblib",
    "resnet50": "resnet50.keras",
    "mobilenetv2": "mobilenetv2.keras",
    "summary": "summary.csv",
    "config": "model_config.json",                                  
}

                                                                                
                                                                                   
DATA_DIR = PROJECT_ROOT / "MLD"
SEED = 42
TEST_SIZE = 0.30                 
VAL_SPLIT = 0.50                                          

                                                                                
GLCM_SHAPE = (64, 768)                                                       
GLCM_DISTANCES = (1, 2, 3)
GLCM_ANGLES = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GLCM_LEVELS = 256
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")
GLCM_N_FEATURES = len(GLCM_PROPS) * len(GLCM_DISTANCES) * len(GLCM_ANGLES)      

                                                                                
CNN_IMG_SIZE = (64, 768)                                                               

                                                                                
                                                                        
                                                                             
MODELS = {
    "knn": {"kind": "glcm", "file": FILES["knn"], "use_scaler": True,
            "display_name": "KNN (GLCM)"},
    "decision_tree": {"kind": "glcm", "file": FILES["decision_tree"], "use_scaler": False,
                      "display_name": "Decision Tree (GLCM)"},
    "svm": {"kind": "glcm", "file": FILES["svm"], "use_scaler": True,
            "display_name": "SVM (GLCM)"},
    "random_forest": {"kind": "glcm", "file": FILES["random_forest"], "use_scaler": False,
                      "display_name": "Random Forest (GLCM)"},
    "mobilenetv2": {"kind": "keras", "file": FILES["mobilenetv2"], "preprocess": "mobilenet_v2",
                    "display_name": "MobileNetV2"},
    "resnet50": {"kind": "keras", "file": FILES["resnet50"], "preprocess": "resnet50",
                 "display_name": "ResNet-50"},
}

                                                                                           
                                                                                          
DEFAULT_MODEL = "svm"


def preprocessing_spec() -> dict:
    """Spesifikasi preprocessing dalam bentuk JSON-able (disimpan ke model_config.json)."""
    return {
        "glcm": {
            "read": "skimage.io.imread(as_gray=True)  # RGBA->rgba2rgb, RGB->rgb2gray, float 0..1",
            "resize_shape_hw": list(GLCM_SHAPE),
            "resize": "skimage.transform.resize(anti_aliasing=True) lalu img_as_ubyte",
            "distances": list(GLCM_DISTANCES),
            "angles_rad": [float(a) for a in GLCM_ANGLES],
            "levels": GLCM_LEVELS,
            "symmetric": True,
            "normed": True,
            "props": list(GLCM_PROPS),
            "n_features": GLCM_N_FEATURES,
            "feature_order": "untuk tiap prop: graycoprops(...).ravel() -> (distance, angle)",
        },
        "cnn": {
            "decode": "tf.io.decode_jpeg(channels=3)",
            "resize_shape_hw": list(CNN_IMG_SIZE),
            "resize": "tf.image.resize(antialias=True)  # bilinear, nilai 0..255 float",
            "normalize": {"mobilenetv2": "mobilenet_v2.preprocess_input  (x/127.5 - 1)",
                          "resnet50": "resnet50.preprocess_input  (RGB->BGR, kurangi mean ImageNet)"},
        },
    }
