"""
KPSS Derin Öğrenme Tabanlı Eğitim Asistanı - Yapılandırma Dosyası
"""

import os
from pathlib import Path

# macOS Apple Silicon üzerinde PyTorch + FAISS OpenMP kütüphane çakışmasını önle
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

# Temel dizinler
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATABASE_DIR = BASE_DIR / "database"
MODEL_DIR = BASE_DIR / "model"
REPORTS_DIR = BASE_DIR / "reports"

# Veri ve veritabanı dosya yolları
INTENTS_PATH = DATA_DIR / "intents.json"
HISTORY_KB_PATH = DATA_DIR / "kpss_history.json"
QUESTIONS_PATH = DATA_DIR / "questions.json"
DATABASE_PATH = DATABASE_DIR / "kpss_assistant.db"

# Model ve rapor dosya yolları
MODEL_PATH = MODEL_DIR / "saved_model.pth"
TRAINING_RESULTS_PATH = REPORTS_DIR / "training_results.json"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"
TRAINING_LOSS_PATH = REPORTS_DIR / "training_loss.png"
ACCURACY_GRAPH_PATH = REPORTS_DIR / "accuracy_graph.png"

# Model hiperparametreleri (M2 8 GB RAM ve küçük/orta Türkçe veri seti için optimize)
MODEL_ARCH = "gru"          # "gru" veya "lstm"
BIDIRECTIONAL = True
EMBEDDING_DIM = 64
HIDDEN_DIM = 64
NUM_LAYERS = 1
DROPOUT = 0.45
MAX_SEQ_LEN = 36
MIN_WORD_FREQ = 1

# Eğitim parametreleri
RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
BATCH_SIZE = 16
EPOCHS = 120
LEARNING_RATE = 0.002
WEIGHT_DECAY = 5e-4
EARLY_STOPPING_PATIENCE = 20

# Çıkarım ve güven eşiği
CONFIDENCE_THRESHOLD = 0.52
LOW_CONFIDENCE_THRESHOLD = 0.35


def get_device() -> torch.device:
    """Apple Silicon MPS varsa onu, yoksa CPU cihazını döndürür."""
    if torch.backends.mps.is_built() and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
