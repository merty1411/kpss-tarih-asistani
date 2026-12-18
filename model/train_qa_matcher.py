"""
PyTorch BiGRU Çapraz-Dikkat QA Eşleştirme Modeli Eğitim Scripti.

Özellikler:
- Grup tabanlı (context bazlı) Eğitim / Doğrulama / Test bölünmesi (veri sızıntısız)
- Sözlük ve zor negatif (hard negative) madenciliğinin yalnızca eğitim kümesi içinde yapılması
- Apple Silicon MPS desteği (yoksa CPU) + Early Stopping
"""

import gzip
import json
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from model.qa_matcher_model import SemanticQACrossMatcher
from model.vocabulary import Vocabulary, preprocess_turkish_text, turkish_lower

UNIFIED_QA_PATH = config.DATA_DIR / "unified_qa.json.gz"
QA_MODEL_PATH = config.MODEL_DIR / "qa_matcher.pth"

QA_MAX_Q_LEN = 28
QA_MAX_P_LEN = 64
QA_BATCH_SIZE = 128
QA_EPOCHS = 18
QA_LR = 0.002
QA_PATIENCE = 4


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def _group_key(context: str) -> str:
    cleaned = turkish_lower(context or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:160]


def format_passage_text(record: Dict) -> str:
    """Aday cevap ve bağlam özetini tek metin halinde biçimlendirir."""
    ans = record.get("answer", "")
    ctx = record.get("context", "")
    if ctx and ctx != ans:
        return f"{ans} . {ctx[:220]}"
    return ans


def load_and_split_qa_dataset() -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Veriyi bağlam gruplarına göre Eğitim (%75), Doğrulama (%12.5) ve Test (%12.5) olarak ayırır."""
    with gzip.open(UNIFIED_QA_PATH, "rt", encoding="utf-8") as f:
        records = json.load(f)

    groups = np.array([_group_key(r["context"]) for r in records])
    indices = np.arange(len(records))

    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=config.RANDOM_SEED)
    train_idx, temp_idx = next(gss1.split(indices, groups=groups))

    temp_groups = groups[temp_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=config.RANDOM_SEED)
    val_rel, test_rel = next(gss2.split(temp_idx, groups=temp_groups))

    return (
        [records[i] for i in train_idx],
        [records[i] for i in temp_idx[val_rel]],
        [records[i] for i in temp_idx[test_rel]],
    )


def _build_pairs_with_hard_negatives(
    records: List[Dict],
    seed: int,
    neg_per_pos: int = 2,
) -> Tuple[List[str], List[str], List[int]]:
    """
    Verilen küme içinde pozitif (1) ve zor+rastgele negatif (0) çiftler üretir.
    Yalnızca kümenin kendi içinden negatif seçerek veri sızıntısını önler.
    """
    rng = np.random.default_rng(seed)
    questions = [r["question"] for r in records]
    passages = [format_passage_text(r) for r in records]
    contexts = [_group_key(r["context"]) for r in records]
    n = len(records)

    # Küme içi TF-IDF ile zor negatif (hard negative) adayları bul
    vec = TfidfVectorizer(
        tokenizer=preprocess_turkish_text,
        token_pattern=None,
        max_features=12000,
    )
    q_mat = vec.fit_transform(questions)
    p_mat = vec.transform(passages)

    pair_q: List[str] = []
    pair_p: List[str] = []
    labels: List[int] = []

    chunk = 512
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        sim_block = (q_mat[start:end] @ p_mat.T).toarray()
        for offset in range(end - start):
            i = start + offset
            # Pozitif örnek
            pair_q.append(questions[i])
            pair_p.append(passages[i])
            labels.append(1)

            # En benzer 12 aday içinden farklı bağlamlı zor negatif seç
            top_cands = np.argpartition(-sim_block[offset], kth=min(15, n - 1))[:16]
            hard_cands = [int(c) for c in top_cands if contexts[c] != contexts[i]]
            if hard_cands:
                hard_idx = int(rng.choice(hard_cands))
            else:
                hard_idx = int((i + rng.integers(1, n)) % n)

            pair_q.append(questions[i])
            pair_p.append(passages[hard_idx])
            labels.append(0)

            if neg_per_pos >= 2:
                rand_idx = int((i + rng.integers(1, n)) % n)
                while contexts[rand_idx] == contexts[i] and n > 10:
                    rand_idx = int((i + rng.integers(1, n)) % n)
                pair_q.append(questions[i])
                pair_p.append(passages[rand_idx])
                labels.append(0)

    return pair_q, pair_p, labels


def _run_pair_epoch(
    model: SemanticQACrossMatcher,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer = None,
) -> Tuple[float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for bq, bp, by in loader:
            bq = bq.to(device)
            bp = bp.to(device)
            by = by.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(bq, bp)
            loss = criterion(logits, by)

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item() * bq.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += (preds == by).sum().item()
            total += bq.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def train_qa_matcher() -> Dict:
    set_seed(config.RANDOM_SEED)
    device = config.get_device()
    print(f"[QA Cross-Matcher Eğitim] Kullanılan cihaz: {device}")

    train_recs, val_recs, test_recs = load_and_split_qa_dataset()
    print(
        f"[Veri Bölünmesi] Eğitim: {len(train_recs)} | Doğrulama: {len(val_recs)} | Test: {len(test_recs)}"
    )

    tr_q, tr_p, tr_y = _build_pairs_with_hard_negatives(train_recs, seed=config.RANDOM_SEED, neg_per_pos=2)
    va_q, va_p, va_y = _build_pairs_with_hard_negatives(val_recs, seed=config.RANDOM_SEED + 1, neg_per_pos=1)
    print(f"[Çift Sayıları] Eğitim çiftleri: {len(tr_y)} | Doğrulama çiftleri: {len(va_y)}")

    # Sözlük yalnızca eğitim verisinden kurulur
    vocab = Vocabulary(min_freq=2, max_seq_len=QA_MAX_P_LEN)
    vocab.build_vocab([r["question"] for r in train_recs] + [format_passage_text(r) for r in train_recs])
    print(f"[QA Sözlük] Benzersiz token sayısı (min_freq=2): {len(vocab)}")

    train_ds = TensorDataset(
        torch.tensor(vocab.encode_batch(tr_q, max_len=QA_MAX_Q_LEN), dtype=torch.long),
        torch.tensor(vocab.encode_batch(tr_p, max_len=QA_MAX_P_LEN), dtype=torch.long),
        torch.tensor(tr_y, dtype=torch.float32),
    )
    val_ds = TensorDataset(
        torch.tensor(vocab.encode_batch(va_q, max_len=QA_MAX_Q_LEN), dtype=torch.long),
        torch.tensor(vocab.encode_batch(va_p, max_len=QA_MAX_P_LEN), dtype=torch.long),
        torch.tensor(va_y, dtype=torch.float32),
    )

    train_loader = DataLoader(train_ds, batch_size=QA_BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=QA_BATCH_SIZE, shuffle=False)

    arch_config = {
        "vocab_size": len(vocab),
        "embedding_dim": 64,
        "hidden_dim": 64,
        "dropout": 0.35,
        "arch": "gru",
        "bidirectional": True,
    }

    model = SemanticQACrossMatcher(**arch_config).to(device)
    # Pozitif/negatif oranı 1:2 olduğu için pos_weight=2.0 dengeler
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.0], device=device))
    val_criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=QA_LR, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    best_state = None
    patience = 0

    for epoch in range(1, QA_EPOCHS + 1):
        tr_loss, tr_acc = _run_pair_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc = _run_pair_epoch(model, val_loader, val_criterion, device)
        scheduler.step(va_loss)

        history["train_loss"].append(round(tr_loss, 6))
        history["val_loss"].append(round(va_loss, 6))
        history["train_acc"].append(round(tr_acc, 6))
        history["val_acc"].append(round(va_acc, 6))

        improved = va_loss < best_val_loss - 1e-4
        if improved:
            best_val_loss = va_loss
            best_val_acc = va_acc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1

        print(
            f"Epoch {epoch:02d}/{QA_EPOCHS} | "
            f"Train Loss: {tr_loss:.4f}, Acc: {tr_acc:.4f} | "
            f"Val Loss: {va_loss:.4f}, Acc: {va_acc:.4f}"
            + (" *" if improved else "")
        )

        if patience >= QA_PATIENCE:
            print(f"[Early Stopping] {epoch}. epochta doğrulama kaybı iyileşmedi.")
            break

    checkpoint = {
        "model_state_dict": best_state,
        "arch_config": arch_config,
        "vocab": vocab.to_dict(),
        "q_max_len": QA_MAX_Q_LEN,
        "p_max_len": QA_MAX_P_LEN,
        "training_history": history,
        "split_info": {
            "train_size": len(train_recs),
            "val_size": len(val_recs),
            "test_size": len(test_recs),
            "train_pairs": len(tr_y),
            "val_pairs": len(va_y),
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 6),
            "best_val_acc": round(best_val_acc, 6),
            "device_used": str(device),
        },
    }
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, QA_MODEL_PATH)
    print(f"[Kayıt] En iyi QA Cross-Matcher ({best_epoch}. epoch) kaydedildi: {QA_MODEL_PATH}")

    from model.evaluate_qa_matcher import evaluate_qa_models
    return evaluate_qa_models(checkpoint=checkpoint, val_recs=val_recs, test_recs=test_recs)


if __name__ == "__main__":
    train_qa_matcher()
