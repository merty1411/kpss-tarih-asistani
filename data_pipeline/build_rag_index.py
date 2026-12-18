"""
Yerel Hibrit RAG Bilgi Parçaları (Knowledge Chunks) ve FAISS Vektör İndeksi Oluşturucu.

Özellikler:
- Harici API kullanmaz; tamamen yerel `model/local_e5_small` (MIT) ile çalışır.
- Kısa SQuAD span'larını doğrudan döndürmek yerine KPSS müfredat notları +
  tekilleştirilmiş tarihsel bağlam pasajlarını birleştirir.
- MacBook Air M2 8 GB RAM için optimize edilmiştir (<25 MB indeks, ~15 ms arama).
"""

import gzip
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
try:
    import faiss
    faiss.omp_set_num_threads(1)
except ImportError:
    faiss = None
from model.vocabulary import turkish_lower

LOCAL_E5_DIR = config.MODEL_DIR / "local_e5_small"
KNOWLEDGE_CHUNKS_PATH = config.DATA_DIR / "knowledge_chunks.json.gz"
FAISS_INDEX_PATH = config.DATA_DIR / "knowledge_index.faiss"
EMBEDDINGS_PATH = config.DATA_DIR / "knowledge_embeddings.npy"
RAG_INDEX_REPORT_PATH = config.REPORTS_DIR / "rag_index_report.json"


def _clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def _split_long_context(text: str, max_chars: int = 780, overlap_chars: int = 160) -> List[str]:
    """Uzun bağlam metinlerini cümle sınırlarını koruyarak örtüşen bilgi parçalarına böler."""
    clean = _clean_ws(text)
    if len(clean) <= max_chars:
        return [clean]

    sentences = re.split(r"(?<=[.!?])\s+", clean)
    windows: List[str] = []
    cur: List[str] = []
    cur_len = 0

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if cur_len + len(sent) + 1 > max_chars and cur:
            windows.append(" ".join(cur))
            # Son 1-2 cümleyi örtüşme (overlap) olarak yeni parçaya taşı
            overlap_buf: List[str] = []
            ov_len = 0
            for prev_s in reversed(cur):
                if ov_len + len(prev_s) + 1 <= overlap_chars:
                    overlap_buf.insert(0, prev_s)
                    ov_len += len(prev_s) + 1
                else:
                    break
            cur = overlap_buf
            cur_len = ov_len
        cur.append(sent)
        cur_len += len(sent) + 1

    if cur:
        last_win = " ".join(cur)
        if not windows or last_win != windows[-1]:
            windows.append(last_win)

    return windows


def _detect_chunk_style(title: str, body: str) -> str:
    t = turkish_lower(f"{title} {body[:180]}")
    if any(k in t for k in ["farklar", "karşılaştır", "arasındaki fark"]):
        return "comparison"
    if any(k in t for k in ["kronoloji", "sırası", "sırasıyla"]):
        return "chronology"
    if any(k in t for k in ["neden yıkıl", "dağılma", "çöküş", "neden durakla", "nedenleri", "sebepleri", "sonuçları"]):
        return "cause_effect"
    return "curriculum_qa"


def build_chunks() -> List[Dict]:
    chunks: List[Dict] = []
    cid = 1

    # 1. KPSS Müfredat Konu & Alt Konu Notları (En yüksek pedagojik kalite - Tier 1)
    with open(config.HISTORY_KB_PATH, "r", encoding="utf-8") as f:
        kb = json.load(f)

    for topic in kb.get("topics", []):
        kp_lines = "\n".join(f"• {kp}" for kp in topic.get("key_points", []))
        body = f"{topic['summary']}\n\n{topic['detailed_explanation']}"
        if kp_lines:
            body += f"\n\nKritik Sınav Notları:\n{kp_lines}"
        chunks.append({
            "chunk_id": cid,
            "tier": 1,
            "chunk_type": "topic_overview",
            "topic": topic["title"],
            "topic_id": topic["id"],
            "source": "KPSS Müfredat Bilgi Havuzu",
            "title": f"{topic['title']} Genel Konu Anlatımı",
            "answer": body,
            "context": topic["detailed_explanation"],
            "keywords": topic.get("keywords", []),
            "is_science_history": False,
        })
        cid += 1

        for sub in topic.get("subtopics", []):
            sub_body = f"{sub['summary']}\n\n{sub['detailed_explanation']}"
            chunks.append({
                "chunk_id": cid,
                "tier": 1,
                "chunk_type": "subtopic_detail",
                "topic": topic["title"],
                "topic_id": topic["id"],
                "source": "KPSS Müfredat Bilgi Havuzu",
                "title": sub["title"],
                "answer": sub_body,
                "context": sub["detailed_explanation"],
                "keywords": sub.get("keywords", []),
                "is_science_history": False,
            })
            cid += 1

    # 2. Doğrulanmış KPSS Müfredat QA / Karşılaştırma / Kronoloji Kayıtları (Tier 1)
    manual_path = config.DATA_DIR / "manual_kpss_qa.json"
    with open(manual_path, "r", encoding="utf-8") as f:
        manual_items = json.load(f)

    seen_manual = set()
    for item in manual_items:
        q_txt = _clean_ws(item.get("question", ""))
        a_txt = (item.get("answer") or "").strip()
        c_txt = _clean_ws(item.get("context", ""))
        if not q_txt or not a_txt or q_txt.lower() in seen_manual:
            continue
        seen_manual.add(q_txt.lower())
        style = _detect_chunk_style(q_txt, a_txt)
        chunks.append({
            "chunk_id": cid,
            "tier": 1,
            "chunk_type": style,
            "topic": item.get("topic", "KPSS Tarih"),
            "topic_id": None,
            "source": item.get("source", "KPSS Müfredat Bilgi Havuzu"),
            "title": q_txt,
            "answer": a_txt,
            "context": c_txt or a_txt,
            "keywords": [],
            "is_science_history": False,
        })
        cid += 1

    # 3. Soru Bankası Doğrulanmış Açıklamaları (Tier 1)
    with open(config.QUESTIONS_PATH, "r", encoding="utf-8") as f:
        qbank = json.load(f).get("questions", [])
    for q in qbank:
        q_txt = _clean_ws(q["question"])
        if q_txt.lower() in seen_manual:
            continue
        cor = q["correct_answer"]
        cor_txt = q["options"][cor]
        exp = _clean_ws(q["explanation"])
        chunks.append({
            "chunk_id": cid,
            "tier": 1,
            "chunk_type": "quiz_fact",
            "topic": q["topic_name"],
            "topic_id": q["topic_id"],
            "source": "KPSS Tarih Soru Bankası",
            "title": q_txt,
            "answer": f"**{cor_txt}**\n\n{exp}",
            "context": exp,
            "keywords": [],
            "is_science_history": False,
        })
        cid += 1

    # 4. Harici Tarih Veri Setlerinden (TurHistQuAD, Nutuk Q&A, TQuAD) Bağlam Bazlı Tekilleştirilmiş Pasajlar
    unified_path = config.DATA_DIR / "unified_qa.json.gz"
    with gzip.open(unified_path, "rt", encoding="utf-8") as f:
        unified = json.load(f)

    ctx_groups: Dict[str, List[Dict]] = defaultdict(list)
    for rec in unified:
        if rec.get("source") == "KPSS Müfredat Bilgi Havuzu":
            continue
        ctx = _clean_ws(rec.get("context", ""))
        if len(ctx) < 40:
            continue
        key = turkish_lower(ctx)[:160]
        ctx_groups[key].append(rec)

    for _, group in ctx_groups.items():
        # En uzun bağlam metnini temsilci pasaj olarak seç ve gerekirse örtüşen parçalara böl
        rep_ctx = max((_clean_ws(r["context"]) for r in group), key=len)
        topic_counts = Counter(r["topic"] for r in group)
        maj_topic = topic_counts.most_common(1)[0][0]
        src_counts = Counter(r["source"] for r in group)
        maj_source = src_counts.most_common(1)[0][0]
        is_sci = maj_topic == "Türk ve İslam Bilim Tarihi (TQuAD)"

        # Gruba bağlı tekil QA çiftlerini topla
        all_group_qas = []
        seen_gq = set()
        for r in group:
            rq = _clean_ws(r["question"])
            ra = _clean_ws(r["answer"])
            if rq and rq.lower() not in seen_gq:
                seen_gq.add(rq.lower())
                all_group_qas.append({"q": rq, "a": ra})

        sub_windows = _split_long_context(rep_ctx, max_chars=780, overlap_chars=160)
        for win in sub_windows:
            win_lower = turkish_lower(win)
            matched_qas = [
                qa for qa in all_group_qas
                if qa["a"] and turkish_lower(qa["a"])[:28] in win_lower
            ]
            sample_qas = (matched_qas or all_group_qas)[:4]
            rep_title = sample_qas[0]["q"] if sample_qas else f"{maj_topic} Kayıtı"
            chunks.append({
                "chunk_id": cid,
                "tier": 3 if is_sci else 2,
                "chunk_type": "historical_passage",
                "topic": maj_topic,
                "topic_id": None,
                "source": maj_source,
                "title": rep_title,
                "answer": win,
                "context": win,
                "sample_qas": sample_qas,
                "keywords": [],
                "is_science_history": is_sci,
            })
            cid += 1

    return chunks


def _chunk_to_embed_text(ch: Dict) -> str:
    """E5-small için zengin passage temsili üretir."""
    qa_hint = ""
    if ch.get("sample_qas"):
        qa_hint = " | ".join(sq["q"] for sq in ch["sample_qas"][:2])
    body = ch["context"] if ch["tier"] > 1 else f"{ch['answer']} {ch['context']}"
    combined = f"passage: {ch['topic']} | {ch['title']} | {qa_hint} | {body}"
    return _clean_ws(combined)[:1200]


def main() -> None:
    if not LOCAL_E5_DIR.exists():
        raise FileNotFoundError(
            f"Yerel embedding modeli bulunamadı: {LOCAL_E5_DIR}. "
            "Önce `intfloat/multilingual-e5-small` modelini `model/local_e5_small` dizinine kaydedin."
        )

    t0 = time.time()
    chunks = build_chunks()
    print(f"[RAG İndeks] Oluşturulan benzersiz bilgi parçası: {len(chunks)}")

    tier_counts = Counter(c["tier"] for c in chunks)
    src_counts = Counter(c["source"] for c in chunks)
    print(f"[RAG İndeks] Tier dağılımı: {dict(tier_counts)} | Kaynaklar: {dict(src_counts)}")

    device_str = "mps" if config.get_device().type == "mps" else "cpu"
    print(f"[RAG İndeks] Embedding modeli yükleniyor (yerel, cihaz={device_str})...")
    embedder = SentenceTransformer(str(LOCAL_E5_DIR), device=device_str, local_files_only=True)

    texts = [_chunk_to_embed_text(c) for c in chunks]
    print("[RAG İndeks] Vektörler hesaplanıyor...")
    embeddings = embedder.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    dim = embeddings.shape[1]
    np.save(str(EMBEDDINGS_PATH), embeddings.astype(np.float16))
    if faiss is not None:
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        faiss.write_index(index, str(FAISS_INDEX_PATH))

    with gzip.open(KNOWLEDGE_CHUNKS_PATH, "wt", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)

    elapsed = round(time.time() - t0, 2)
    report = {
        "total_chunks": len(chunks),
        "embedding_dim": int(dim),
        "embedding_model": "intfloat/multilingual-e5-small (yerel önbellek)",
        "tier_counts": {str(k): v for k, v in tier_counts.items()},
        "source_counts": dict(src_counts),
        "faiss_index_size_kb": round(FAISS_INDEX_PATH.stat().st_size / 1024, 1),
        "chunks_file_size_kb": round(KNOWLEDGE_CHUNKS_PATH.stat().st_size / 1024, 1),
        "build_seconds": elapsed,
    }
    with open(RAG_INDEX_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"[RAG İndeks] Tamamlandı ({elapsed}s): {report}")


if __name__ == "__main__":
    main()
