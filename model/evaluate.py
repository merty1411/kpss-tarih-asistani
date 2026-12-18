"""
Eğitilmiş PyTorch Niyet Sınıflandırma Modelini Değerlendirme ve Raporlama Modülü.

Üretilen çıktılar (gerçek model tahminlerinden):
- reports/training_results.json (Doğruluk, Precision, Recall, F1, sınıf bazlı rapor, örnek tahminler)
- reports/training_loss.png
- reports/accuracy_graph.png
- reports/confusion_matrix.png
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from model.chatbot_model import IntentClassifier
from model.vocabulary import Vocabulary


def _predict_dataset(
    model: IntentClassifier,
    vocab: Vocabulary,
    texts: List[str],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Verilen metin listesi üzerinde gerçek model çıkarımı yapar."""
    model.eval()
    encoded = torch.tensor(vocab.encode_batch(texts), dtype=torch.long).to(device)
    with torch.no_grad():
        probs = model.predict_proba(encoded).cpu().numpy()
    preds = probs.argmax(axis=1)
    confidences = probs.max(axis=1)
    return preds, confidences


def _plot_loss_and_accuracy(history: Dict[str, List[float]], best_epoch: int) -> None:
    """Eğitim/doğrulama kaybı ve doğruluk grafiklerini kaydeder."""
    epochs = list(range(1, len(history["train_loss"]) + 1))
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Kayıp (Loss) Grafiği
    plt.figure(figsize=(9, 5.5))
    plt.plot(epochs, history["train_loss"], label="Eğitim Kaybı (Train Loss)", linewidth=2.2, color="#1d4ed8")
    plt.plot(epochs, history["val_loss"], label="Doğrulama Kaybı (Val Loss)", linewidth=2.2, color="#0ea5e9")
    if best_epoch > 0:
        plt.axvline(x=best_epoch, color="#f59e0b", linestyle="--", linewidth=1.6, label=f"En İyi Epoch ({best_epoch})")
    plt.title("Eğitim ve Doğrulama Kaybı (Cross-Entropy Loss)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Epoch", fontsize=11)
    plt.ylabel("Kayıp (Loss)", fontsize=11)
    plt.grid(alpha=0.25, linestyle="--")
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(config.TRAINING_LOSS_PATH, dpi=180)
    plt.close()

    # 2. Doğruluk (Accuracy) Grafiği
    plt.figure(figsize=(9, 5.5))
    plt.plot(epochs, [a * 100 for a in history["train_acc"]], label="Eğitim Doğruluğu (%)", linewidth=2.2, color="#0f766e")
    plt.plot(epochs, [a * 100 for a in history["val_acc"]], label="Doğrulama Doğruluğu (%)", linewidth=2.2, color="#2563eb")
    if best_epoch > 0:
        plt.axvline(x=best_epoch, color="#f59e0b", linestyle="--", linewidth=1.6, label=f"En İyi Epoch ({best_epoch})")
    plt.title("Eğitim ve Doğrulama Doğruluğu (Accuracy)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Epoch", fontsize=11)
    plt.ylabel("Doğruluk (%)", fontsize=11)
    plt.ylim(0, 105)
    plt.grid(alpha=0.25, linestyle="--")
    plt.legend(frameon=True, loc="lower right")
    plt.tight_layout()
    plt.savefig(config.ACCURACY_GRAPH_PATH, dpi=180)
    plt.close()


def _plot_confusion_matrix(cm: np.ndarray, class_names: List[str]) -> None:
    """Test seti karmaşıklık matrisi (Confusion Matrix) grafiğini kaydeder."""
    plt.figure(figsize=(11, 9))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Örnek Sayısı"},
    )
    plt.title("Test Verisi Karmaşıklık Matrisi (Confusion Matrix)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Tahmin Edilen Niyet", fontsize=11)
    plt.ylabel("Gerçek Niyet", fontsize=11)
    plt.xticks(rotation=40, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(config.CONFUSION_MATRIX_PATH, dpi=180)
    plt.close()


def evaluate_and_save_reports(
    checkpoint: Optional[dict] = None,
    x_train: Optional[List[str]] = None,
    y_train: Optional[List[str]] = None,
    x_val: Optional[List[str]] = None,
    y_val: Optional[List[str]] = None,
    x_test: Optional[List[str]] = None,
    y_test: Optional[List[str]] = None,
) -> Dict:
    """Kaydedilmiş modeli değerlendirir ve JSON + PNG raporlarını üretir."""
    if checkpoint is None:
        checkpoint = torch.load(config.MODEL_PATH, map_location="cpu", weights_only=False)

    if any(v is None for v in (x_train, y_train, x_val, y_val, x_test, y_test)):
        from model.train import create_stratified_splits, load_intent_dataset

        texts, labels, _ = load_intent_dataset(config.INTENTS_PATH)
        x_train, x_val, x_test, y_train, y_val, y_test = create_stratified_splits(
            texts, labels, config.RANDOM_SEED
        )

    device = config.get_device()
    vocab = Vocabulary.from_dict(checkpoint["vocab"])
    label2idx = checkpoint["label2idx"]
    idx2label = {int(k): v for k, v in checkpoint["idx2label"].items()}
    class_names = [idx2label[i] for i in range(len(idx2label))]

    model = IntentClassifier(**checkpoint["arch_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Gerçek tahminler
    train_preds, _ = _predict_dataset(model, vocab, x_train, device)
    val_preds, _ = _predict_dataset(model, vocab, x_val, device)
    test_preds, test_confs = _predict_dataset(model, vocab, x_test, device)

    y_train_true = np.array([label2idx[y] for y in y_train])
    y_val_true = np.array([label2idx[y] for y in y_val])
    y_test_true = np.array([label2idx[y] for y in y_test])

    train_acc = float(accuracy_score(y_train_true, train_preds))
    val_acc = float(accuracy_score(y_val_true, val_preds))
    test_acc = float(accuracy_score(y_test_true, test_preds))

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_test_true, test_preds, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_test_true, test_preds, average="weighted", zero_division=0
    )

    cls_report = classification_report(
        y_test_true,
        test_preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test_true, test_preds, labels=list(range(len(class_names))))

    # Grafikler
    _plot_loss_and_accuracy(
        checkpoint["training_history"],
        checkpoint["split_info"]["best_epoch"],
    )
    _plot_confusion_matrix(cm, class_names)

    # Test kümesinden örnek tahmin sonuçları (her sınıftan en az 1 örnek seç)
    sample_predictions = []
    seen_classes = set()
    for text, true_label, pred_idx, conf in zip(x_test, y_test, test_preds, test_confs):
        if true_label not in seen_classes or len(sample_predictions) < 15:
            pred_label = idx2label[int(pred_idx)]
            sample_predictions.append({
                "text": text,
                "true_intent": true_label,
                "predicted_intent": pred_label,
                "confidence": round(float(conf), 4),
                "correct": bool(true_label == pred_label),
            })
            seen_classes.add(true_label)
        if len(seen_classes) == len(class_names) and len(sample_predictions) >= 15:
            break

    per_class_metrics = {}
    for name in class_names:
        m = cls_report[name]
        per_class_metrics[name] = {
            "precision": round(float(m["precision"]), 4),
            "recall": round(float(m["recall"]), 4),
            "f1_score": round(float(m["f1-score"]), 4),
            "support": int(m["support"]),
        }

    results = {
        "model_architecture": checkpoint["arch_config"],
        "split_info": checkpoint["split_info"],
        "metrics": {
            "train_accuracy": round(train_acc, 4),
            "validation_accuracy": round(val_acc, 4),
            "test_accuracy": round(test_acc, 4),
            "macro_precision": round(float(macro_p), 4),
            "macro_recall": round(float(macro_r), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_precision": round(float(weighted_p), 4),
            "weighted_recall": round(float(weighted_r), 4),
            "weighted_f1": round(float(weighted_f1), 4),
        },
        "per_class_metrics": per_class_metrics,
        "class_names": class_names,
        "confusion_matrix": cm.tolist(),
        "training_history": checkpoint["training_history"],
        "sample_predictions": sample_predictions,
    }

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.TRAINING_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(
        f"\n[Değerlendirme Sonuçları]\n"
        f"  Eğitim Doğruluğu     : {train_acc * 100:.2f}%\n"
        f"  Doğrulama Doğruluğu  : {val_acc * 100:.2f}%\n"
        f"  Test Doğruluğu       : {test_acc * 100:.2f}%\n"
        f"  Macro Precision      : {macro_p * 100:.2f}%\n"
        f"  Macro Recall         : {macro_r * 100:.2f}%\n"
        f"  Macro F1-Score       : {macro_f1 * 100:.2f}%\n"
        f"  Raporlar kaydedildi  : {config.REPORTS_DIR}"
    )
    return results


if __name__ == "__main__":
    evaluate_and_save_reports()
