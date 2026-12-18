"""
TF-IDF + Cosine Similarity Referans Sistemi ile PyTorch BiGRU Çapraz-Dikkat QA Eşleştirici
Modelinin Aynı Test Verisi Üzerinde Değerlendirilmesi ve Grafik Üretimi.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from model.qa_matcher_model import SemanticQACrossMatcher
from model.vocabulary import Vocabulary, preprocess_turkish_text

QA_RESULTS_PATH = config.REPORTS_DIR / "qa_evaluation_results.json"
QA_LOSS_PLOT = config.REPORTS_DIR / "qa_training_loss.png"
QA_ACC_PLOT = config.REPORTS_DIR / "qa_accuracy_graph.png"
QA_CM_PLOT = config.REPORTS_DIR / "qa_confusion_matrix.png"
QA_CMP_PLOT = config.REPORTS_DIR / "qa_comparison_chart.png"


def _score_pairs_in_batches(
    model: SemanticQACrossMatcher,
    vocab: Vocabulary,
    questions: List[str],
    passages: List[str],
    device: torch.device,
    q_max_len: int = 28,
    p_max_len: int = 64,
    batch_size: int = 256,
) -> np.ndarray:
    """(soru, aday) çiftleri için PyTorch BiGRU eşleşme olasılıklarını hesaplar."""
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(questions), batch_size):
            bq = torch.tensor(
                vocab.encode_batch(questions[i : i + batch_size], max_len=q_max_len),
                dtype=torch.long,
            ).to(device)
            bp = torch.tensor(
                vocab.encode_batch(passages[i : i + batch_size], max_len=p_max_len),
                dtype=torch.long,
            ).to(device)
            p = model.predict_proba(bq, bp).cpu().numpy()
            probs.append(p)
    return np.concatenate(probs)


def _plot_qa_curves(history: Dict, best_epoch: int) -> None:
    epochs = list(range(1, len(history["train_loss"]) + 1))
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8.5, 5))
    plt.plot(epochs, history["train_loss"], label="Eğitim Kaybı (BCE)", linewidth=2.2, color="#173b6c")
    plt.plot(epochs, history["val_loss"], label="Doğrulama Kaybı (BCE)", linewidth=2.2, color="#0ea5e9")
    if best_epoch > 0:
        plt.axvline(x=best_epoch, color="#f59e0b", linestyle="--", label=f"En İyi Epoch ({best_epoch})")
    plt.title("BiGRU QA Eşleştirici - Eğitim ve Doğrulama Kaybı", fontsize=12.5, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Kayıp (Loss)")
    plt.grid(alpha=0.25, linestyle="--")
    plt.legend()
    plt.tight_layout()
    plt.savefig(QA_LOSS_PLOT, dpi=180)
    plt.close()

    plt.figure(figsize=(8.5, 5))
    plt.plot(epochs, [a * 100 for a in history["train_acc"]], label="Eğitim Doğruluğu (%)", linewidth=2.2, color="#0f766e")
    plt.plot(epochs, [a * 100 for a in history["val_acc"]], label="Doğrulama Doğruluğu (%)", linewidth=2.2, color="#2563eb")
    if best_epoch > 0:
        plt.axvline(x=best_epoch, color="#f59e0b", linestyle="--", label=f"En İyi Epoch ({best_epoch})")
    plt.title("BiGRU QA Eşleştirici - Eğitim ve Doğrulama Doğruluğu", fontsize=12.5, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Doğruluk (%)")
    plt.ylim(40, 102)
    plt.grid(alpha=0.25, linestyle="--")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(QA_ACC_PLOT, dpi=180)
    plt.close()


def _plot_confusion_and_comparison(
    tfidf_cm: np.ndarray,
    bigru_cm: np.ndarray,
    tfidf_ret: Dict,
    bigru_ret: Dict,
    tfidf_pw: Dict,
    bigru_pw: Dict,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    labels = ["Eşleşmiyor (0)", "Eşleşiyor (1)"]

    sns.heatmap(tfidf_cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=axes[0], cbar=False)
    axes[0].set_title("TF-IDF Referans - Confusion Matrix", fontweight="bold")
    axes[0].set_xlabel("Tahmin")
    axes[0].set_ylabel("Gerçek")

    sns.heatmap(bigru_cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=axes[1], cbar=False)
    axes[1].set_title("PyTorch BiGRU - Confusion Matrix", fontweight="bold")
    axes[1].set_xlabel("Tahmin")
    axes[1].set_ylabel("Gerçek")

    plt.tight_layout()
    plt.savefig(QA_CM_PLOT, dpi=180)
    plt.close()

    metrics_labels = ["Recall@1", "Recall@3", "Recall@5", "MRR@5", "Çift Doğruluğu", "Çift F1-Score"]
    tfidf_vals = [
        tfidf_ret["recall_at_1"] * 100,
        tfidf_ret["recall_at_3"] * 100,
        tfidf_ret["recall_at_5"] * 100,
        tfidf_ret["mrr_at_5"] * 100,
        tfidf_pw["accuracy"] * 100,
        tfidf_pw["f1_score"] * 100,
    ]
    bigru_vals = [
        bigru_ret["recall_at_1"] * 100,
        bigru_ret["recall_at_3"] * 100,
        bigru_ret["recall_at_5"] * 100,
        bigru_ret["mrr_at_5"] * 100,
        bigru_pw["accuracy"] * 100,
        bigru_pw["f1_score"] * 100,
    ]

    x = np.arange(len(metrics_labels))
    width = 0.35
    plt.figure(figsize=(10.5, 5))
    b1 = plt.bar(x - width / 2, tfidf_vals, width, label="TF-IDF + Cosine (Referans)", color="#7dd3fc")
    b2 = plt.bar(x + width / 2, bigru_vals, width, label="PyTorch BiGRU Cross-Attention", color="#173b6c")
    plt.xticks(x, metrics_labels, rotation=12)
    plt.ylabel("Skor (%)")
    plt.ylim(0, 108)
    plt.title("Aynı Test Verisinde TF-IDF vs PyTorch BiGRU Karşılaştırması", fontsize=12.5, fontweight="bold")
    plt.grid(axis="y", alpha=0.25, linestyle="--")
    plt.legend()

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(QA_CMP_PLOT, dpi=180)
    plt.close()


def evaluate_qa_models(
    checkpoint: dict = None,
    val_recs: List[Dict] = None,
    test_recs: List[Dict] = None,
) -> Dict:
    """Aynı test kümesi üzerinde TF-IDF referansı ile PyTorch BiGRU modelini karşılaştırır."""
    from model.train_qa_matcher import (
        QA_MODEL_PATH,
        _build_pairs_with_hard_negatives,
        format_passage_text,
        load_and_split_qa_dataset,
    )

    if checkpoint is None:
        checkpoint = torch.load(QA_MODEL_PATH, map_location="cpu", weights_only=False)
    train_recs, d_val, d_test = load_and_split_qa_dataset()
    if val_recs is None:
        val_recs = d_val
    if test_recs is None:
        test_recs = d_test

    device = config.get_device()
    vocab = Vocabulary.from_dict(checkpoint["vocab"])
    model = SemanticQACrossMatcher(**checkpoint["arch_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    q_max_len = checkpoint.get("q_max_len", 28)
    p_max_len = checkpoint.get("p_max_len", 64)

    # 1. TF-IDF yalnızca eğitim verisi üzerinden fit edilir (sızıntı yok)
    tfidf = TfidfVectorizer(
        tokenizer=preprocess_turkish_text,
        token_pattern=None,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    tfidf.fit([r["question"] for r in train_recs] + [format_passage_text(r) for r in train_recs])

    # 2. İkili Eşleşme (Zor Negatifli Dengeli Test Çiftleri: 1 pozitif + 1 negatif)
    va_q, va_p, va_y = _build_pairs_with_hard_negatives(val_recs, seed=config.RANDOM_SEED + 10, neg_per_pos=1)
    te_q, te_p, te_y = _build_pairs_with_hard_negatives(test_recs, seed=config.RANDOM_SEED + 20, neg_per_pos=1)

    va_tfidf_scores = np.sum(tfidf.transform(va_q).multiply(tfidf.transform(va_p)).toarray(), axis=1)
    te_tfidf_scores = np.sum(tfidf.transform(te_q).multiply(tfidf.transform(te_p)).toarray(), axis=1)

    # Doğrulama kümesinden TF-IDF eşiği seç
    va_y_arr = np.array(va_y)
    best_tfidf_thr = 0.1
    best_tfidf_f1 = -1.0
    for thr in np.linspace(0.01, 0.5, 50):
        _, _, f1, _ = precision_recall_fscore_support(va_y_arr, (va_tfidf_scores >= thr).astype(int), average="binary", zero_division=0)
        if f1 > best_tfidf_f1:
            best_tfidf_f1 = float(f1)
            best_tfidf_thr = float(thr)

    te_y_arr = np.array(te_y)
    te_tfidf_pred = (te_tfidf_scores >= best_tfidf_thr).astype(int)
    t_acc = float(accuracy_score(te_y_arr, te_tfidf_pred))
    t_p, t_r, t_f1, _ = precision_recall_fscore_support(te_y_arr, te_tfidf_pred, average="binary", zero_division=0)
    tfidf_cm = confusion_matrix(te_y_arr, te_tfidf_pred, labels=[0, 1])
    tfidf_pw = {
        "accuracy": round(t_acc, 4),
        "precision": round(float(t_p), 4),
        "recall": round(float(t_r), 4),
        "f1_score": round(float(t_f1), 4),
        "threshold": round(best_tfidf_thr, 4),
    }

    te_bigru_probs = _score_pairs_in_batches(model, vocab, te_q, te_p, device, q_max_len, p_max_len)
    te_bigru_pred = (te_bigru_probs >= 0.5).astype(int)
    b_acc = float(accuracy_score(te_y_arr, te_bigru_pred))
    b_p, b_r, b_f1, _ = precision_recall_fscore_support(te_y_arr, te_bigru_pred, average="binary", zero_division=0)
    bigru_cm = confusion_matrix(te_y_arr, te_bigru_pred, labels=[0, 1])
    bigru_pw = {
        "accuracy": round(b_acc, 4),
        "precision": round(float(b_p), 4),
        "recall": round(float(b_r), 4),
        "f1_score": round(float(b_f1), 4),
        "threshold": 0.5,
    }

    # 3. Sıralama (Retrieval & Reranking) Değerlendirmesi:
    # 2849 test sorusu havuzunda TF-IDF sıralaması vs Top-20 aday üzerinde PyTorch BiGRU sıralaması
    test_q_all = [r["question"] for r in test_recs]
    test_p_all = [format_passage_text(r) for r in test_recs]
    test_sim_tfidf = (tfidf.transform(test_q_all) @ tfidf.transform(test_p_all).T).toarray()

    n_test = len(test_recs)
    top_k_cand = 20

    def _eval_rank_list(ranked_indices_list: List[np.ndarray]) -> Dict[str, float]:
        r1 = r3 = r5 = 0
        mrr = 0.0
        for idx, top_idx in enumerate(ranked_indices_list):
            if idx == top_idx[0]:
                r1 += 1
            if idx in top_idx[:3]:
                r3 += 1
            if idx in top_idx[:5]:
                r5 += 1
                rank = int(np.where(top_idx[:5] == idx)[0][0]) + 1
                mrr += 1.0 / rank
        return {
            "recall_at_1": round(r1 / n_test, 4),
            "recall_at_3": round(r3 / n_test, 4),
            "recall_at_5": round(r5 / n_test, 4),
            "mrr_at_5": round(mrr / n_test, 4),
        }

    tfidf_ranked = [np.argsort(-test_sim_tfidf[i])[:top_k_cand] for i in range(n_test)]
    tfidf_ret = _eval_rank_list(tfidf_ranked)

    # BiGRU Reranker: TF-IDF tarafından getirilen ilk 20 adayı PyTorch BiGRU ile yeniden sırala
    rerank_q = []
    rerank_p = []
    for i in range(n_test):
        for cand_idx in tfidf_ranked[i]:
            rerank_q.append(test_q_all[i])
            rerank_p.append(test_p_all[cand_idx])

    rerank_probs = _score_pairs_in_batches(model, vocab, rerank_q, rerank_p, device, q_max_len, p_max_len, batch_size=512)
    rerank_probs = rerank_probs.reshape(n_test, top_k_cand)

    bigru_ranked = []
    for i in range(n_test):
        order = np.argsort(-rerank_probs[i])
        bigru_ranked.append(tfidf_ranked[i][order])
    bigru_ret = _eval_rank_list(bigru_ranked)

    _plot_qa_curves(checkpoint["training_history"], checkpoint["split_info"]["best_epoch"])
    _plot_confusion_and_comparison(tfidf_cm, bigru_cm, tfidf_ret, bigru_ret, tfidf_pw, bigru_pw)

    # Örnek test soruları için BiGRU sıralama sonuçları
    sample_matches = []
    for i in range(min(12, n_test)):
        best_cand = int(bigru_ranked[i][0])
        best_prob = float(rerank_probs[i, np.argmax(rerank_probs[i])])
        sample_matches.append({
            "question": test_recs[i]["question"],
            "true_topic": test_recs[i]["topic"],
            "true_source": test_recs[i]["source"],
            "expected_answer": test_recs[i]["answer"],
            "predicted_answer": test_recs[best_cand]["answer"],
            "predicted_source": test_recs[best_cand]["source"],
            "confidence": round(best_prob, 4),
            "exact_hit": bool(best_cand == i),
        })

    results = {
        "model_architecture": checkpoint["arch_config"],
        "split_info": checkpoint["split_info"],
        "test_pool_size": n_test,
        "test_pairs_count": len(te_y),
        "tfidf_baseline": {
            "retrieval": tfidf_ret,
            "pairwise": tfidf_pw,
            "confusion_matrix": tfidf_cm.tolist(),
        },
        "pytorch_bigru": {
            "retrieval": bigru_ret,
            "pairwise": bigru_pw,
            "confusion_matrix": bigru_cm.tolist(),
        },
        "training_history": checkpoint["training_history"],
        "sample_matches": sample_matches,
    }

    with open(QA_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n=== AYNI TEST VERİSİNDE TF-IDF vs PyTorch BiGRU KARŞILAŞTIRMASI ===")
    print(f"Test Havuzu: {n_test} | İkili Test Çifti (Zor Negatifli): {len(te_y)}")
    print(
        f"TF-IDF Referans -> R@1: {tfidf_ret['recall_at_1']*100:.2f}% | R@3: {tfidf_ret['recall_at_3']*100:.2f}% | "
        f"R@5: {tfidf_ret['recall_at_5']*100:.2f}% | MRR@5: {tfidf_ret['mrr_at_5']:.4f} | "
        f"Çift Acc: {tfidf_pw['accuracy']*100:.2f}% | Çift F1: {tfidf_pw['f1_score']*100:.2f}%"
    )
    print(
        f"PyTorch BiGRU   -> R@1: {bigru_ret['recall_at_1']*100:.2f}% | R@3: {bigru_ret['recall_at_3']*100:.2f}% | "
        f"R@5: {bigru_ret['recall_at_5']*100:.2f}% | MRR@5: {bigru_ret['mrr_at_5']:.4f} | "
        f"Çift Acc: {bigru_pw['accuracy']*100:.2f}% | Çift F1: {bigru_pw['f1_score']*100:.2f}%"
    )
    return results


if __name__ == "__main__":
    evaluate_qa_models()
