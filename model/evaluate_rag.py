"""
Akademik Karşılaştırmalı Retrieval ve Çekimser Kalma (Abstention) Değerlendirme Scripti.

Karşılaştırılan Mimariler (aynı görülmemiş GroupShuffleSplit test soruları üzerinde):
1. TF-IDF + Cosine Similarity (Referans Sistem)
2. PyTorch BiGRU Çapraz-Dikkat Sıralayıcı (qa_matcher.pth)
3. Hibrit Yerel RAG (BM25 + multilingual-e5-small FAISS + RRF)

Hesaplanan Metrikler (Bölüm 7):
- Precision@1, Precision@3, Precision@5
- Recall@1, Recall@3, Recall@5
- MRR@5
- Eşanlamlı İfade Tutarlılığı (Paraphrase Consistency)
- Kapsam Dışı / Bilgi Eksikliğinde Çekimser Kalma Başarısı & Yanlış Cevap Oranı
"""

import gzip
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
import faiss
faiss.omp_set_num_threads(1)
from model.qa_predictor import QASemanticPredictor, _extract_content_tokens, _tokenize_for_tfidf
from model.rag_retriever import HybridRAGRetriever, _tokenize_bm25
from model.train_qa_matcher import load_and_split_qa_dataset
from model.vocabulary import turkish_lower

RAG_EVAL_REPORT_PATH = config.REPORTS_DIR / "rag_evaluation_results.json"
RAG_COMPARE_CHART_PATH = config.REPORTS_DIR / "rag_architecture_comparison.png"
ABSTENTION_CHART_PATH = config.REPORTS_DIR / "abstention_evaluation.png"


def _is_chunk_hit(chunk: Dict, expected_answer: str, expected_context: str) -> bool:
    """Getirilen bilgi parçasının beklenen cevap veya bağlamı içerip içermediğini kontrol eder."""
    c_body = turkish_lower(f"{chunk.get('answer', '')} {chunk.get('context', '')}")
    exp_a = turkish_lower((expected_answer or "").strip())
    exp_c = turkish_lower((expected_context or "").strip())
    if exp_a and len(exp_a) >= 4 and exp_a[:40] in c_body:
        return True
    if exp_c and len(exp_c) >= 35 and exp_c[:50] in c_body:
        return True
    return False


def _compute_ranking_metrics(hits_matrix: List[List[bool]]) -> Dict[str, float]:
    n = max(len(hits_matrix), 1)
    p1 = sum(1 for row in hits_matrix if len(row) >= 1 and row[0]) / n
    p3 = sum(sum(row[:3]) / 3.0 for row in hits_matrix) / n
    p5 = sum(sum(row[:5]) / 5.0 for row in hits_matrix) / n
    r1 = sum(1 for row in hits_matrix if any(row[:1])) / n
    r3 = sum(1 for row in hits_matrix if any(row[:3])) / n
    r5 = sum(1 for row in hits_matrix if any(row[:5])) / n
    mrr = 0.0
    for row in hits_matrix:
        for rank, is_hit in enumerate(row[:5], start=1):
            if is_hit:
                mrr += 1.0 / rank
                break
    return {
        "precision_at_1": round(p1, 4),
        "precision_at_3": round(p3, 4),
        "precision_at_5": round(p5, 4),
        "recall_at_1": round(r1, 4),
        "recall_at_3": round(r3, 4),
        "recall_at_5": round(r5, 4),
        "mrr_at_5": round(mrr / n, 4),
    }


def evaluate_all() -> Dict:
    t0 = time.time()
    rag = HybridRAGRetriever()
    qa_pred = QASemanticPredictor()

    _, _, test_recs = load_and_split_qa_dataset()
    rng = np.random.default_rng(config.RANDOM_SEED)
    eval_size = min(400, len(test_recs))
    sample_indices = sorted(rng.choice(len(test_recs), size=eval_size, replace=False).tolist())
    eval_recs = [test_recs[i] for i in sample_indices]

    # Korpus olarak knowledge_chunks üzerinde aynı 400 görülmemiş soruyla karşılaştırma yap
    chunk_texts = [
        f"{c['topic']} {c['title']} {c['answer']} {c['context'][:320]}"
        for c in rag.chunks
    ]
    tfidf_vec = TfidfVectorizer(
        tokenizer=_tokenize_for_tfidf,
        token_pattern=None,
        ngram_range=(1, 2),
        max_features=60000,
        sublinear_tf=True,
    )
    chunk_tfidf_mat = tfidf_vec.fit_transform(chunk_texts)
    q_tfidf_mat = tfidf_vec.transform([r["question"] for r in eval_recs])

    tfidf_hits: List[List[bool]] = []
    bigru_hits: List[List[bool]] = []
    hybrid_hits: List[List[bool]] = []

    for row_i, rec in enumerate(eval_recs):
        q_txt = rec["question"]
        exp_a = rec["answer"]
        exp_c = rec["context"]

        # 1. TF-IDF Baseline Top-5
        sims = (q_tfidf_mat[row_i] @ chunk_tfidf_mat.T).toarray().ravel()
        top20 = np.argpartition(-sims, kth=19)[:20]
        top20 = top20[np.argsort(-sims[top20])]
        tfidf_hits.append([_is_chunk_hit(rag.chunks[int(idx)], exp_a, exp_c) for idx in top20[:5]])

        # 2. PyTorch BiGRU Cross-Matcher Reranking over Top-20 TF-IDF candidates
        cand_passages = [
            f"{rag.chunks[int(idx)]['title']} . {rag.chunks[int(idx)]['context'][:220]}"
            for idx in top20
        ]
        q_ids = torch.tensor(
            qa_pred.vocab.encode_batch([q_txt] * len(top20), max_len=qa_pred.q_max_len),
            dtype=torch.long,
        ).to(qa_pred.device)
        p_ids = torch.tensor(
            qa_pred.vocab.encode_batch(cand_passages, max_len=qa_pred.p_max_len),
            dtype=torch.long,
        ).to(qa_pred.device)
        with torch.no_grad():
            probs = qa_pred.model.predict_proba(q_ids, p_ids).cpu().numpy()
        rerank_order = np.argsort(-probs)[:5]
        bigru_hits.append([
            _is_chunk_hit(rag.chunks[int(top20[int(pos)])], exp_a, exp_c)
            for pos in rerank_order
        ])

        # 3. Hibrit Yerel RAG (BM25 + multilingual-e5-small FAISS + RRF) Top-5
        h_res = rag.retrieve(q_txt, top_k=5)
        hybrid_hits.append([_is_chunk_hit(c, exp_a, exp_c) for c in h_res["results"][:5]])

    tfidf_metrics = _compute_ranking_metrics(tfidf_hits)
    bigru_metrics = _compute_ranking_metrics(bigru_hits)
    hybrid_metrics = _compute_ranking_metrics(hybrid_hits)

    # Eşanlamlılık ve Kapsam Dışı Çekimser Kalma Değerlendirmesi (20 zorlu sorgu)
    benchmark_suite = [
        # (sorgu, beklenir_mi, beklenen_anahtar_kelime)
        ("Osmanlı neden yıkıldı?", True, "fransız ihtilali"),
        ("Osmanlı Devleti'nin dağılma sebepleri nelerdir?", True, "milliyetçilik"),
        ("Osmanlı'nın çöküşüne yol açan faktörler neler?", True, "dağılma"),
        ("Tanzimat ve Islahat Fermanı arasındaki farklar nelerdir?", True, "gayrimüslim"),
        ("Sened-i İttifak ile Tanzimat arasındaki fark nedir?", True, "ayan"),
        ("Kurtuluş Savaşı kronolojisi nedir?", True, "1919"),
        ("Atatürk inkılapları kronolojisi nasıldır?", True, "1924"),
        ("İlteriş Kağan kimdir?", True, "göktürk"),
        ("Kütahya-Eskişehir Savaşları kimlerle yapıldı?", True, "yunan"),
        ("Malazgirt Savaşı önemi nedir?", True, "1071"),
        # Kapsam dışı veya bilgi havuzunda olmayan sorular (çekimser kalmalı!)
        ("Zorbulunmaz Kağan kimdir?", False, None),
        ("Kıvılcım Paşa Antlaşması ne zaman imzalandı?", False, None),
        ("Bugün İstanbul'da hava durumu nasıl olacak?", False, None),
        ("Kuantum mekaniği temel denklemleri nelerdir?", False, None),
        ("Sütlaç tatlısı nasıl pişirilir?", False, None),
        ("Brezilya futbol ligi son şampiyonu kim?", False, None),
        ("Napolyon Waterloo savaşında nasıl yenildi?", False, None),
        ("Antik Maya takvimi kaç günden oluşur?", False, None),
        ("Python ile web scraping nasıl yapılır?", False, None),
        ("Mars gezegeni Güneş etrafında kaç günde döner?", False, None),
    ]

    in_domain_total = sum(1 for _, exp, _ in benchmark_suite if exp)
    ood_total = sum(1 for _, exp, _ in benchmark_suite if not exp)
    in_domain_correct = 0
    ood_abstained = 0
    false_answer_on_ood = 0
    case_details = []

    for q_txt, should_answer, expected_kw in benchmark_suite:
        res = rag.retrieve(q_txt, top_k=3)
        answered = bool(res["is_confident"] and res["best_match"])
        top_ans = (res["best_match"]["answer"] if res["best_match"] else "") or ""
        if should_answer:
            ok = answered and (expected_kw in turkish_lower(top_ans))
            if ok:
                in_domain_correct += 1
        else:
            ok = not answered
            if ok:
                ood_abstained += 1
            else:
                false_answer_on_ood += 1
        case_details.append({
            "query": q_txt,
            "expected_answerable": should_answer,
            "predicted_confident": answered,
            "confidence": res["confidence"],
            "query_type": res["query_type"],
            "passed": ok,
            "top_source": res["best_match"]["source"] if res["best_match"] else None,
        })

    abstention_metrics = {
        "in_domain_accuracy": round(in_domain_correct / max(in_domain_total, 1), 4),
        "abstention_accuracy": round(ood_abstained / max(ood_total, 1), 4),
        "false_answer_rate": round(false_answer_on_ood / max(ood_total, 1), 4),
        "in_domain_total": in_domain_total,
        "in_domain_passed": in_domain_correct,
        "ood_total": ood_total,
        "ood_abstained": ood_abstained,
        "cases": case_details,
    }

    report = {
        "test_pool_size": eval_size,
        "knowledge_chunks_total": len(rag.chunks),
        "elapsed_seconds": round(time.time() - t0, 2),
        "models": {
            "TF-IDF + Cosine": tfidf_metrics,
            "PyTorch BiGRU Cross-Matcher": bigru_metrics,
            "Hibrit RAG (BM25 + E5-Small FAISS + RRF)": hybrid_metrics,
        },
        "abstention_and_consistency": abstention_metrics,
    }

    with open(RAG_EVAL_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    _save_charts(report)
    print(json.dumps(
        {
            "models": report["models"],
            "in_domain_accuracy": abstention_metrics["in_domain_accuracy"],
            "abstention_accuracy": abstention_metrics["abstention_accuracy"],
            "false_answer_rate": abstention_metrics["false_answer_rate"],
        },
        ensure_ascii=False,
        indent=2,
    ))
    return report


def _save_charts(report: Dict) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    models = report["models"]
    names = ["TF-IDF\n(Referans)", "PyTorch BiGRU\nCross-Matcher", "Hibrit RAG\n(BM25+E5+FAISS)"]
    keys = ["TF-IDF + Cosine", "PyTorch BiGRU Cross-Matcher", "Hibrit RAG (BM25 + E5-Small FAISS + RRF)"]

    metrics_to_plot = [
        ("Precision@1", "precision_at_1"),
        ("Recall@1", "recall_at_1"),
        ("Recall@5", "recall_at_5"),
        ("MRR@5", "mrr_at_5"),
    ]

    x = np.arange(len(names))
    width = 0.19
    colors = ["#94a3b8", "#64748b", "#1d4ed8", "#0f2744"]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for i, (label, mkey) in enumerate(metrics_to_plot):
        vals = [models[k][mkey] * 100 for k in keys]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=label, color=colors[i])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("Skor (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Bilgi Getirme (Retrieval) Mimarileri Karşılaştırması (Görülmemiş Test Kümesi)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(RAG_COMPARE_CHART_PATH, dpi=150)
    plt.close(fig)

    # Çekimser kalma ve kapsam içi tutarlılık grafiği
    abs_m = report["abstention_and_consistency"]
    fig2, ax2 = plt.subplots(figsize=(6.8, 4.0))
    cat_labels = ["KPSS İçi Tutarlılık\n(Doğru Cevap)", "Kapsam Dışı Çekimser\nKalma Başarısı", "Yanlış Cevap Oranı\n(Hallucination)"]
    cat_vals = [
        abs_m["in_domain_accuracy"] * 100,
        abs_m["abstention_accuracy"] * 100,
        abs_m["false_answer_rate"] * 100,
    ]
    bar_colors = ["#0f2744", "#1d4ed8", "#dc2626"]
    bars2 = ax2.bar(cat_labels, cat_vals, color=bar_colors, width=0.52)
    for bar, v in zip(bars2, cat_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"%{v:.1f}", ha="center", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Oran (%)")
    ax2.set_title("Eşanlamlı Tutarlılık ve Çekimser Kalma Performansı")
    ax2.grid(axis="y", alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(ABSTENTION_CHART_PATH, dpi=150)
    plt.close(fig2)


if __name__ == "__main__":
    evaluate_all()
