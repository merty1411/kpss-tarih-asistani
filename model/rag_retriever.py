"""
Yerel Hibrit RAG (BM25 + multilingual-e5-small FAISS + RRF + BiGRU Doğrulama) Servisi.

Özellikler:
- Tamamen yerel çalışır (`model/local_e5_small`, `local_files_only=True`, sıfır harici API).
- İki sinyali Reciprocal Rank Fusion (RRF) ile birleştirir:
  1) Yoğun Anlamsal Arama (multilingual-e5-small + FAISS IndexFlatIP) -> eşanlamlılar (yıkıldı/dağılma/çöküş)
  2) Seyrek Terim Arama (BM25Okapi + Türkçe önek kökleri) -> özel adlar, tarihler, terimler
- Soru türüne duyarlı (neden-sonuç, karşılaştırma, kronoloji, konu anlatımı, tanım) yeniden sıralama
  ve sıkı çekimser kalma (abstention) eşiği içerir.
"""

import gzip
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from rank_bm25 import BM25Okapi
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
from model.qa_predictor import _extract_content_tokens
from model.vocabulary import turkish_lower

LOCAL_E5_DIR = config.MODEL_DIR / "local_e5_small"
KNOWLEDGE_CHUNKS_PATH = config.DATA_DIR / "knowledge_chunks.json.gz"
FAISS_INDEX_PATH = config.DATA_DIR / "knowledge_index.faiss"
EMBEDDINGS_PATH = config.DATA_DIR / "knowledge_embeddings.npy"

SCIENCE_TERMS: Set[str] = {
    "biruni", "farabi", "harizmi", "harezmi", "ibn", "sina", "ali kuşçu", "piri reis",
    "seydi ali", "takiyüddin", "katip çelebi", "hezarfen", "usturlap", "quadrant",
    "matrakçı", "astronomi", "trigonometri", "cebir", "tıp", "geometri", "galen",
    "rasathane", "bilim", "mühendislik", "kimya", "fizik", "elkitabı",
}

OUT_OF_DOMAIN_TOPICS: Set[str] = {
    "hava durumu", "yağmur", "dolar", "euro", "bitcoin", "borsa", "futbol", "maç",
    "tarif", "makarna", "pizza", "python", "javascript", "excel", "photoshop",
    "mars gezegeni", "kedi", "diyet", "şampiyonlar ligi", "burç", "astroloji",
    "maya takvimi", "napolyon", "waterloo", "antik mısır", "japonya şogun",
    "viking", "samuray", "aztek", "inka", "fransız ihtilali"  # Wait: Fransız İhtilali affects Ottoman! Do NOT block!
}
OUT_OF_DOMAIN_TOPICS.discard("fransız ihtilali")


def detect_query_type(query: str) -> str:
    """Kullanıcının sorusunun pedagojik türünü belirler."""
    q = turkish_lower(query)
    if any(k in q for k in ["fark", "karşılaştır", "benzer", "kıyasla", "arasındaki"]):
        return "karsilastirma"
    if any(k in q for k in ["kronoloji", "sırası", "sırayla", "hangi yıl", "hangi tarihte", "ne zaman"]):
        return "kronoloji"
    if any(k in q for k in [
        "neden", "niçin", "niye", "sebep", "sebepleri", "faktör",
        "etken", "sonuç", "sonuçları", "yıkıl", "dağıl", "çöküş", "gerile", "durakla",
    ]):
        return "neden_sonuc"
    if any(k in q for k in ["anlat", "özetle", "özet", "konu anlatımı", "hakkında bilgi"]):
        return "konu_anlatimi"
    return "tanim_bilgi"


def _tokenize_bm25(text: str) -> List[str]:
    """BM25 için durak-kelimesiz kök/önek tokenları üretir (sahte 4-harf çakışmalarını önler)."""
    words = _extract_content_tokens(text)
    toks: List[str] = []
    for w in words:
        toks.append(w)
        if len(w) >= 6 and not w.isdigit():
            toks.append(w[:5])
    return toks


class HybridRAGRetriever:
    """BM25 + multilingual-e5-small (FAISS) + RRF tabanlı tamamen yerel KPSS RAG getirici."""

    def __init__(
        self,
        chunks_path: Optional[Path] = None,
        index_path: Optional[Path] = None,
        embed_model_dir: Optional[Path] = None,
        embeddings_path: Optional[Path] = None,
    ):
        self.chunks_path = Path(chunks_path or KNOWLEDGE_CHUNKS_PATH)
        self.index_path = Path(index_path or FAISS_INDEX_PATH)
        self.embeddings_path = Path(embeddings_path or EMBEDDINGS_PATH)
        self.embed_model_dir = Path(embed_model_dir or LOCAL_E5_DIR)
        self.device_str = "mps" if config.get_device().type == "mps" else "cpu"

        self.chunks: List[Dict] = []
        self.index = None
        self.embeddings: Optional[np.ndarray] = None
        self.embedder: Optional[SentenceTransformer] = None
        self.bm25: Optional[BM25Okapi] = None
        self.chunk_search_texts: List[str] = []

        self._load_resources()

    def _load_resources(self) -> None:
        if not self.chunks_path.exists() or (not self.embeddings_path.exists() and not self.index_path.exists()):
            raise FileNotFoundError(
                "RAG indeks dosyaları bulunamadı. Önce `python data_pipeline/build_rag_index.py` çalıştırın."
            )
        if not self.embed_model_dir.exists():
            raise FileNotFoundError(
                f"Yerel embedding modeli bulunamadı: {self.embed_model_dir}."
            )

        with gzip.open(self.chunks_path, "rt", encoding="utf-8") as f:
            self.chunks = json.load(f)

        if self.embeddings_path.exists():
            self.embeddings = np.load(str(self.embeddings_path)).astype(np.float32)
        elif faiss is not None and self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))
        else:
            raise RuntimeError("Vektör indeksi için `knowledge_embeddings.npy` veya `faiss` paketi gerekli.")

        self.embedder = SentenceTransformer(
            str(self.embed_model_dir),
            device=self.device_str,
            local_files_only=True,
        )

        tokenized_corpus: List[List[str]] = []
        self.chunk_search_texts = []
        for ch in self.chunks:
            qa_str = " ".join(sq["q"] for sq in ch.get("sample_qas", [])[:3])
            search_str = f"{ch['topic']} {ch['title']} {qa_str} {ch['context']}"
            if ch["tier"] == 1:
                search_str = f"{ch['topic']} {ch['title']} {ch['answer']} {ch['context']}"
            self.chunk_search_texts.append(search_str)
            tokenized_corpus.append(_tokenize_bm25(search_str))

        self.bm25 = BM25Okapi(tokenized_corpus)

    def _is_explicit_science_query(self, norm_q: str) -> bool:
        return any(term in norm_q for term in SCIENCE_TERMS)

    def _lexical_hit_ratio(self, content_words: List[str], chunk_idx: int) -> float:
        if not content_words:
            return 0.0
        chunk_tokens = set(_tokenize_bm25(self.chunk_search_texts[chunk_idx]))
        hits = 0
        for w in content_words:
            if w in chunk_tokens:
                hits += 1
            elif len(w) >= 6 and w[:5] in chunk_tokens:
                hits += 1
        return hits / len(content_words)

    def _missing_rare_anchor(self, content_words: List[str], chunk_idx: int) -> bool:
        """Sorudaki ayırt edici nadir kelimenin aday metinde hiç geçmediğini tespit eder."""
        if not content_words or self.bm25 is None:
            return False
        idf_dict = self.bm25.idf
        # Korpusta hiç geçmeyen (OOV) veya en yüksek IDF'li >=5 harfli kelimeyi seç
        anchor = max(
            content_words,
            key=lambda w: float(idf_dict.get(w, 999.0)) if len(w) >= 5 else 0.0,
        )
        if len(anchor) < 5:
            return False
        chunk_tokens = set(_tokenize_bm25(self.chunk_search_texts[chunk_idx]))
        if anchor in chunk_tokens:
            return False
        if len(anchor) >= 6 and anchor[:5] in chunk_tokens:
            return False
        # Eğer anchor korpusta neredeyse hiç geçmiyorsa (OOV) veya nadir bir özel varlıksa eksiktir
        is_oov_or_rare = anchor not in idf_dict or float(idf_dict.get(anchor, 0.0)) >= 6.5
        return is_oov_or_rare

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        pool_k: int = 40,
        dense_threshold: float = 0.785,
    ) -> Dict:
        """
        Hibrit (FAISS + BM25 + RRF) arama yapar ve çekimser kalma kontrolüyle sonuç döndürür.
        """
        norm_q = turkish_lower(query or "").strip()
        if not norm_q:
            return {
                "is_confident": False,
                "confidence": 0.0,
                "query_type": "tanim_bilgi",
                "results": [],
                "best_match": None,
                "related_questions": [],
            }

        query_type = detect_query_type(query)
        content_words = _extract_content_tokens(query)
        if not content_words:
            return {
                "is_confident": False,
                "confidence": 0.0,
                "query_type": query_type,
                "results": [],
                "best_match": None,
                "related_questions": [],
            }

        # Kapsam dışı açık anahtar kelimeler için erken güvenlik bariyeri
        if any(ood in norm_q for ood in OUT_OF_DOMAIN_TOPICS):
            return {
                "is_confident": False,
                "confidence": 0.15,
                "query_type": query_type,
                "results": [],
                "best_match": None,
                "related_questions": [],
            }

        # 1. Yoğun vektör araması ("query: " E5 formatı; NumPy veya FAISS)
        q_emb = self.embedder.encode(
            [f"query: {query}"],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        k_dense = min(pool_k, len(self.chunks))
        dense_rank: Dict[int, int] = {}
        dense_sim_map: Dict[int, float] = {}
        all_dense_sims: Optional[np.ndarray] = None

        if self.embeddings is not None:
            all_dense_sims = self.embeddings @ q_emb[0]
            top_dense = np.argpartition(-all_dense_sims, kth=k_dense - 1)[:k_dense]
            top_dense = top_dense[np.argsort(-all_dense_sims[top_dense])]
            for rank, idx in enumerate(top_dense.tolist()):
                dense_rank[idx] = rank + 1
                dense_sim_map[idx] = float(all_dense_sims[idx])
        else:
            d_scores, d_indices = self.index.search(q_emb, k_dense)
            for rank, (idx, score) in enumerate(zip(d_indices[0].tolist(), d_scores[0].tolist())):
                if idx >= 0:
                    dense_rank[idx] = rank + 1
                    dense_sim_map[idx] = float(score)

        # 2. Seyrek BM25 araması
        q_bm25_toks = _tokenize_bm25(query)
        bm25_scores = self.bm25.get_scores(q_bm25_toks) if q_bm25_toks else np.zeros(len(self.chunks))
        k_bm25 = min(pool_k, len(self.chunks))
        bm25_top = np.argpartition(-bm25_scores, kth=k_bm25 - 1)[:k_bm25]
        bm25_top = bm25_top[np.argsort(-bm25_scores[bm25_top])]
        bm25_rank: Dict[int, int] = {}
        for rank, idx in enumerate(bm25_top.tolist()):
            if bm25_scores[idx] > 0:
                bm25_rank[idx] = rank + 1

        max_bm25 = float(bm25_scores[bm25_top[0]]) if len(bm25_top) > 0 else 0.0

        # Aday havuzunu birleştir
        candidate_indices = set(dense_rank.keys()) | set(bm25_rank.keys())
        if not candidate_indices:
            return {
                "is_confident": False,
                "confidence": 0.0,
                "query_type": query_type,
                "results": [],
                "best_match": None,
                "related_questions": [],
            }

        # Tüm adaylar için eksik dense benzerliklerini doğrudan hesapla (doğru kalibrasyon için)
        explicit_sci = self._is_explicit_science_query(norm_q)
        scored_candidates: List[Tuple[float, int, float, float, float]] = []
        rrf_k = 40.0

        for idx in candidate_indices:
            ch = self.chunks[idx]
            dr = dense_rank.get(idx)
            br = bm25_rank.get(idx)
            d_sim = dense_sim_map.get(idx)
            if d_sim is None:
                if all_dense_sims is not None:
                    d_sim = float(all_dense_sims[idx])
                else:
                    vec = self.index.reconstruct(int(idx))
                    d_sim = float(np.dot(q_emb[0], vec))

            b_norm = (float(bm25_scores[idx]) / max(max_bm25, 1e-6)) if max_bm25 > 0 else 0.0
            lex_hit = self._lexical_hit_ratio(content_words, idx)

            rrf = (1.0 / (rrf_k + dr) if dr else 0.0) + (0.85 / (rrf_k + br) if br else 0.0)

            # Tier & Soru Türü uyumu
            tier_bonus = 0.0
            if ch["tier"] == 1 and d_sim >= 0.78 and (lex_hit >= 0.30 or b_norm >= 0.25):
                tier_bonus += 0.016
                if query_type == "karsilastirma" and ch["chunk_type"] == "comparison":
                    tier_bonus += 0.035
                elif query_type == "kronoloji" and ch["chunk_type"] == "chronology":
                    tier_bonus += 0.035
                elif query_type == "neden_sonuc" and ch["chunk_type"] == "cause_effect":
                    tier_bonus += 0.035
                elif query_type == "konu_anlatimi" and ch["chunk_type"] in {"topic_overview", "subtopic_detail"}:
                    tier_bonus += 0.025
                elif ch["chunk_type"] in {"comparison", "chronology", "cause_effect", "topic_overview"}:
                    tier_bonus += 0.006

            # Bilim tarihi TQuAD kayıtları açıkça bilim/bilgin sorulmadıysa ana KPSS tarih akışını bastırmasın
            if ch.get("is_science_history") and not explicit_sci:
                tier_bonus -= 0.022

            # İkili yoğun + sözcüksel skor
            total_score = rrf + 0.08 * max(0.0, d_sim - 0.70) + 0.018 * lex_hit + tier_bonus
            scored_candidates.append((total_score, idx, d_sim, b_norm, lex_hit))

        scored_candidates.sort(key=lambda x: x[0], reverse=True)

        top_items: List[Dict] = []
        for total_score, idx, d_sim, b_norm, lex_hit in scored_candidates[:top_k]:
            ch = self.chunks[idx]
            top_items.append({
                "chunk_id": ch["chunk_id"],
                "tier": ch["tier"],
                "chunk_type": ch["chunk_type"],
                "topic": ch["topic"],
                "topic_id": ch.get("topic_id"),
                "source": ch["source"],
                "title": ch["title"],
                "answer": ch["answer"],
                "context": ch["context"],
                "sample_qas": ch.get("sample_qas", []),
                "dense_sim": round(d_sim, 4),
                "bm25_norm": round(b_norm, 4),
                "lex_overlap": round(lex_hit, 4),
                "rrf_score": round(total_score, 5),
            })

        best = top_items[0]
        best_orig_idx = scored_candidates[0][1]
        missing_anchor = self._missing_rare_anchor(content_words, best_orig_idx)

        # Çekimser kalma kararı: anlamsal eşik + içerik sinyali + nadir/özel varlık doğrulaması
        has_semantic_and_lexical = (
            best["dense_sim"] >= dense_threshold
            and (best["lex_overlap"] >= 0.45 or best["dense_sim"] >= 0.855)
        )
        # Tier 3 (TQuAD genel/bilim kayıtları) açık bilim sorusu değilse ek eşik uygula
        tier3_blocked = (best["tier"] == 3 and not explicit_sci and best["dense_sim"] < 0.86)
        # Sorudaki en ayırt edici nadir kelime adayda hiç yoksa (ör. 'Zorbulunmaz Kağan') yüksek yoğun kesinlik yoksa reddet
        anchor_blocked = (missing_anchor and best["dense_sim"] < 0.865)

        is_confident = bool(
            has_semantic_and_lexical
            and not tier3_blocked
            and not anchor_blocked
            and not (len(content_words) <= 3 and best["lex_overlap"] == 0.0 and best["dense_sim"] < 0.86)
        )

        # Güven skoru kalibrasyonu [0.05 .. 0.98]
        raw_conf = min(
            0.98,
            max(
                0.05,
                0.55 * max(0.0, (best["dense_sim"] - 0.72) / 0.22)
                + 0.30 * best["lex_overlap"]
                + 0.15 * best["bm25_norm"],
            ),
        )
        if not is_confident:
            raw_conf = min(raw_conf, 0.38)

        # İlgili sorular
        related_questions: List[str] = []
        seen_rel = {best["title"].strip().lower()}
        for cand in top_items[1:]:
            rel_q = cand["title"].strip()
            if rel_q.lower() not in seen_rel and len(rel_q) >= 10:
                seen_rel.add(rel_q.lower())
                related_questions.append(rel_q)
            if len(related_questions) >= 3:
                break

        return {
            "is_confident": is_confident,
            "confidence": round(float(raw_conf), 4),
            "query_type": query_type,
            "results": top_items,
            "best_match": best,
            "related_questions": related_questions,
        }
