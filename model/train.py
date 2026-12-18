"""
PyTorch Niyet Sınıflandırma Modeli Eğitim Scripti.

Özellikler:
- Eğitim / Doğrulama / Test stratified ayrımı (veri sızıntısını önler)
- Sözlüğün yalnızca eğitim verisi üzerinden kurulması
- Apple Silicon MPS desteği (yoksa otomatik CPU)
- Overfitting önlemek için Dropout, Weight Decay, Label Smoothing ve Early Stopping
- Gerçek eğitim geçmişi ve model ağırlıklarının kaydedilmesi
"""

import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

# Proje kökünü import yoluna ekle
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from model.chatbot_model import IntentClassifier
from model.evaluate import evaluate_and_save_reports
from model.vocabulary import Vocabulary


def set_seed(seed: int) -> None:
    """Tekrarlanabilir (reproducible) sonuçlar için rastgelelik tohumlarını sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def load_intent_dataset(intents_path: Path) -> Tuple[List[str], List[str], List[str]]:
    """intents.json dosyasından cümleleri, etiketleri ve sınıf listesini yükler."""
    with open(intents_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    texts: List[str] = []
    labels: List[str] = []
    intent_names: List[str] = []

    for item in data["intents"]:
        tag = item["intent"]
        intent_names.append(tag)
        for pattern in item["patterns"]:
            texts.append(pattern)
            labels.append(tag)

    return texts, labels, sorted(intent_names)


def create_stratified_splits(
    texts: List[str],
    labels: List[str],
    seed: int,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    """Veriyi eğitim (%70), doğrulama (%15) ve test (%15) olarak katmanlı ayırır."""
    temp_ratio = config.VAL_RATIO + config.TEST_RATIO
    x_train, x_temp, y_train, y_temp = train_test_split(
        texts,
        labels,
        test_size=temp_ratio,
        random_state=seed,
        stratify=labels,
    )
    relative_test = config.TEST_RATIO / temp_ratio
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=relative_test,
        random_state=seed,
        stratify=y_temp,
    )
    return x_train, x_val, x_test, y_train, y_val, y_test


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer = None,
) -> Tuple[float, float]:
    """Tek bir epoch için eğitim veya doğrulama adımını çalıştırır."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(batch_x)
            loss = criterion(logits, batch_y)

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item() * batch_x.size(0)
            preds = logits.argmax(dim=-1)
            correct += (preds == batch_y).sum().item()
            total += batch_x.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def train_model() -> Dict:
    """Modeli eğitir, en iyi ağırlıkları kaydeder ve akademik raporları üretir."""
    set_seed(config.RANDOM_SEED)
    device = config.get_device()
    print(f"[Eğitim] Kullanılan cihaz: {device}")

    texts, labels, intent_names = load_intent_dataset(config.INTENTS_PATH)
    label2idx = {name: idx for idx, name in enumerate(intent_names)}
    idx2label = {idx: name for name, idx in label2idx.items()}

    x_train, x_val, x_test, y_train, y_val, y_test = create_stratified_splits(
        texts, labels, config.RANDOM_SEED
    )

    print(
        f"[Veri Seti] Toplam: {len(texts)} | Eğitim: {len(x_train)} | "
        f"Doğrulama: {len(x_val)} | Test: {len(x_test)} | Sınıf Sayısı: {len(intent_names)}"
    )

    # Sözlük yalnızca eğitim kümesinden oluşturulur
    vocab = Vocabulary(min_freq=config.MIN_WORD_FREQ, max_seq_len=config.MAX_SEQ_LEN)
    vocab.build_vocab(x_train)
    print(f"[Sözlük] Benzersiz kelime/token sayısı: {len(vocab)}")

    x_train_ids = torch.tensor(vocab.encode_batch(x_train), dtype=torch.long)
    x_val_ids = torch.tensor(vocab.encode_batch(x_val), dtype=torch.long)
    y_train_ids = torch.tensor([label2idx[y] for y in y_train], dtype=torch.long)
    y_val_ids = torch.tensor([label2idx[y] for y in y_val], dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(x_train_ids, y_train_ids),
        batch_size=config.BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(x_val_ids, y_val_ids),
        batch_size=config.BATCH_SIZE,
        shuffle=False,
    )

    arch_config = {
        "vocab_size": len(vocab),
        "embedding_dim": config.EMBEDDING_DIM,
        "hidden_dim": config.HIDDEN_DIM,
        "num_classes": len(intent_names),
        "num_layers": config.NUM_LAYERS,
        "dropout": config.DROPOUT,
        "arch": config.MODEL_ARCH,
        "bidirectional": config.BIDIRECTIONAL,
    }

    model = IntentClassifier(**arch_config).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    best_state = None
    patience_counter = 0

    for epoch in range(1, config.EPOCHS + 1):
        train_loss, train_acc = _run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = _run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        history["train_loss"].append(round(train_loss, 6))
        history["val_loss"].append(round(val_loss, 6))
        history["train_acc"].append(round(train_acc, 6))
        history["val_acc"].append(round(val_acc, 6))

        improved = val_loss < best_val_loss - 1e-4
        if improved:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch == 1 or epoch % 10 == 0 or improved:
            print(
                f"Epoch {epoch:03d}/{config.EPOCHS} | "
                f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}"
                + (" *" if improved else "")
            )

        if patience_counter >= config.EARLY_STOPPING_PATIENCE:
            print(f"[Early Stopping] {epoch}. epochta doğrulama kaybı iyileşmediği için durduruldu.")
            break

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": best_state,
        "arch_config": arch_config,
        "vocab": vocab.to_dict(),
        "label2idx": label2idx,
        "idx2label": idx2label,
        "training_history": history,
        "split_info": {
            "total_samples": len(texts),
            "train_size": len(x_train),
            "val_size": len(x_val),
            "test_size": len(x_test),
            "random_seed": config.RANDOM_SEED,
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 6),
            "best_val_acc": round(best_val_acc, 6),
            "device_used": str(device),
        },
    }
    torch.save(checkpoint, config.MODEL_PATH)
    print(f"[Kayıt] En iyi model ({best_epoch}. epoch) kaydedildi: {config.MODEL_PATH}")

    # Değerlendirme ve grafik oluşturma
    results = evaluate_and_save_reports(
        checkpoint=checkpoint,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
    )
    return results


if __name__ == "__main__":
    train_model()
