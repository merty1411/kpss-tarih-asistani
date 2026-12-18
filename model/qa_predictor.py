"""
PyTorch BiGRU Çapraz-Dikkat QA Eşleştirici Çıkarım (Inference) Servisi.

İki aşamalı bellek-dostu mimari (MacBook Air M2 8 GB RAM için optimize):
1. Durak-Kelime (Stopword) Temizlemeli Kaba Aday Getirme:
   'kimdir', 'nedir', 'nasıl' gibi genel soru kalıplarının sahte eşleşme üretmesini
   engellemek için durak kelimeler ayıklanır ve yalnızca anlamlı içerik kelimeleri
   üzerinden 22.200+ kayıt içinden adaylar getirilir.
2. Derin Öğrenme Sıralama + İçerik Doğrulama:
   Eğitilmiş PyTorch BiGRU Çapraz-Dikkat modeli adayları puanlar; ardından sorudaki
   anahtar içerik kelimelerinin aday metinde gerçekten bulunup bulunmadığı doğrulanır.
   Bulunmuyorsa düşük güven döndürülür ve uydurma cevap verilmez.
"""

import gzip
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from model.qa_matcher_model import SemanticQACrossMatcher
from model.train_qa_matcher import QA_MODEL_PATH, UNIFIED_QA_PATH, format_passage_text
from model.vocabulary import Vocabulary, preprocess_turkish_text

# Soru kalıpları ve işlev kelimeleri (bunlar tek başına konu/kişi eşleşmesi sayılmaz)
QA_STOPWORDS: Set[str] = {
    "neden", "niçin", "niye", "nasıl", "nasıldır", "zaman",
    "mı", "mi", "mu", "mü", "mısın", "misin", "musun", "müsün",
    "ve", "veya", "ile", "bir", "bu", "şu", "o", "da", "de", "dahi",
    "için", "gibi", "kadar", "olarak", "olan", "oldu", "olmuştur", "olmuş",
    "edildi", "edilmiştir", "yapıldı", "yapılmıştır", "yapılan", "verilen",
    "hakkında", "ilgili", "bilgi", "ver", "verir", "anlat", "anlatır",
    "özetle", "özetler", "açıkla", "açıklar", "söyle", "daha", "en", "çok",
    "var", "yok", "tarihinde", "yılında", "döneminde", "karşı",
}

_INTERROGATIVE_RE = re.compile(
    r"^(?:"
    r"kim(?:ler|lerdi|lere|leri|lerden|lerle|le|e|i|in|de|den|dir|di)?|"
    r"hangi(?:si|siydi|leri|sine|sinde|sinden|siyle|leriyle|leridir|dir)?|"
    r"nere(?:si|siydi|de|dedir|deydi|ye|den|leri|lerde|lerden|dir)?|"
    r"ne(?:dir|ydi|ler|lerdi|lerdir|yi|ye|den|yle|lerle)?|"
    r"kaç(?:ta|a|ı|ıncı|tır|tı)?"
    r")$"
)


def _extract_content_tokens(text: str) -> List[str]:
    """Ön işlemden geçen tokenlardan pfx öneklerini ve tüm çekimli soru kalıplarını çıkarır."""
    raw = preprocess_turkish_text(text)
    content: List[str] = []
    for tok in raw:
        if tok.startswith("pfx:"):
            continue
        if tok in QA_STOPWORDS or _INTERROGATIVE_RE.match(tok) or len(tok) <= 1:
            continue
        content.append(tok)
    return content


def _tokenize_for_tfidf(text: str) -> List[str]:
    """TF-IDF için durak kelimelerden arındırılmış içerik + 4/5 karakter kök öneki tokenları döndürür."""
    words = _extract_content_tokens(text)
    tokens: List[str] = []
    for w in words:
        tokens.append(w)
        if len(w) >= 6 and not w.isdigit():
            tokens.append(f"pfx:{w[:5]}")
        elif len(w) >= 4 and not w.isdigit():
            tokens.append(f"pfx4:{w[:4]}")
    return tokens


def _content_overlap_ratio(query_words: List[str], candidate_text: str) -> float:
    """Kullanıcı sorusundaki içerik kelimelerinin aday metinde (tam veya 4/5-harf kök olarak) geçme oranını hesaplar."""
    if not query_words:
        return 0.0
    cand_words = _extract_content_tokens(candidate_text)
    cand_set = set(cand_words)
    cand_pfx4 = {cw[:4] for cw in cand_words if len(cw) >= 4 and not cw.isdigit()}
    cand_pfx5 = {cw[:5] for cw in cand_words if len(cw) >= 6 and not cw.isdigit()}
    hits = 0
    for w in query_words:
        if w in cand_set:
            hits += 1
        elif len(w) >= 6 and w[:5] in cand_pfx5:
            hits += 1
        elif len(w) >= 4 and w[:4] in cand_pfx4:
            hits += 1
    return hits / len(query_words)


class QASemanticPredictor:
    """Eğitilmiş BiGRU Çapraz-Dikkat modeli ile KPSS Tarih soru-cevap eşleştirme servisi."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        dataset_path: Optional[Path] = None,
    ):
        self.model_path = Path(model_path or QA_MODEL_PATH)
        self.dataset_path = Path(dataset_path or UNIFIED_QA_PATH)
        self.device = config.get_device()

        self.records: List[Dict] = []
        self.questions: List[str] = []
        self.passages: List[str] = []
        self.search_texts: List[str] = []
        self.tfidf: Optional[TfidfVectorizer] = None
        self.question_matrix = None
        self.passage_matrix = None

        self.model: Optional[SemanticQACrossMatcher] = None
        self.vocab: Optional[Vocabulary] = None
        self.q_max_len: int = 28
        self.p_max_len: int = 64

        self._load_resources()

    def _load_resources(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"QA model dosyası bulunamadı: {self.model_path}. "
                "Önce `python model/train_qa_matcher.py` çalıştırın."
            )
        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Ortak veri seti bulunamadı: {self.dataset_path}. "
                "Önce `python data_pipeline/prepare_datasets.py` çalıştırın."
            )

        with gzip.open(self.dataset_path, "rt", encoding="utf-8") as f:
            self.records = json.load(f)

        self.passages = [format_passage_text(r) for r in self.records]
        questions_corpus = [r["question"] for r in self.records]
        self.questions = questions_corpus
        passages_corpus = [f"{r['answer']} {r['context'][:260]}" for r in self.records]
        self.search_texts = [f"{q} {p}" for q, p in zip(questions_corpus, passages_corpus)]

        self.tfidf = TfidfVectorizer(
            tokenizer=_tokenize_for_tfidf,
            token_pattern=None,
            ngram_range=(1, 2),
            min_df=1,
            max_features=60000,
            sublinear_tf=True,
        )
        self.tfidf.fit(questions_corpus + passages_corpus)
        self.question_matrix = self.tfidf.transform(questions_corpus)
        self.passage_matrix = self.tfidf.transform(passages_corpus)

        checkpoint = torch.load(self.model_path, map_location="cpu", weights_only=False)
        self.vocab = Vocabulary.from_dict(checkpoint["vocab"])
        self.q_max_len = checkpoint.get("q_max_len", 28)
        self.p_max_len = checkpoint.get("p_max_len", 64)

        self.model = SemanticQACrossMatcher(**checkpoint["arch_config"]).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def search_and_rank(self, query: str, top_k: int = 24) -> Dict:
        """
        Kullanıcı sorusu için en uygun KPSS Tarih cevabını, kaynağını, konusunu ve
        ilgili öneri sorularını döndürür.
        """
        query_content_words = _extract_content_tokens(query)
        if not query_content_words:
            return {
                "is_confident": False,
                "confidence": 0.0,
                "tfidf_score": 0.0,
                "best_match": None,
                "related_questions": [],
            }

        # 1. Aşama: Durak kelimelerden arındırılmış TF-IDF ile aday kayıtları getir
        q_vec = self.tfidf.transform([query])
        q_sims = (q_vec @ self.question_matrix.T).toarray().ravel()
        p_sims = (q_vec @ self.passage_matrix.T).toarray().ravel()
        tfidf_sims = 0.60 * q_sims + 0.40 * p_sims

        k = min(top_k, len(self.records))
        top_indices = np.argpartition(-tfidf_sims, kth=k - 1)[:k]
        top_indices = top_indices[np.argsort(-tfidf_sims[top_indices])]

        max_tfidf = float(tfidf_sims[top_indices[0]]) if len(top_indices) > 0 else 0.0
        if max_tfidf < 0.08:
            return {
                "is_confident": False,
                "confidence": 0.0,
                "tfidf_score": round(max_tfidf, 4),
                "best_match": None,
                "related_questions": [],
            }

        # 2. Aşama: PyTorch BiGRU Çapraz-Dikkat modeli ile adayları puanla
        cand_questions = [query] * len(top_indices)
        cand_passages = [self.passages[int(i)] for i in top_indices]

        q_ids = torch.tensor(
            self.vocab.encode_batch(cand_questions, max_len=self.q_max_len),
            dtype=torch.long,
        ).to(self.device)
        p_ids = torch.tensor(
            self.vocab.encode_batch(cand_passages, max_len=self.p_max_len),
            dtype=torch.long,
        ).to(self.device)

        with torch.no_grad():
            bigru_probs = self.model.predict_proba(q_ids, p_ids).cpu().numpy()

        # 3. Aşama: Hem soru-tarafı hem bağlam-tarafı içerik kelimesi örtüşme doğrulaması
        overlaps = np.array([
            _content_overlap_ratio(query_content_words, self.search_texts[int(i)])
            for i in top_indices
        ])
        q_overlaps = np.array([
            _content_overlap_ratio(query_content_words, self.questions[int(i)])
            for i in top_indices
        ])
        q_precisions = np.array([
            len(set(query_content_words) & set(_extract_content_tokens(self.questions[int(i)])))
            / max(len(_extract_content_tokens(self.questions[int(i)])), 1)
            for i in top_indices
        ])

        q_cand_sims = q_sims[top_indices]
        p_cand_sims = np.clip(p_sims[top_indices] * 2.0, 0.0, 1.0)
        exact_q_bonus = np.where(q_cand_sims >= 0.85, 0.25, 0.0)
        rerank_scores = (
            0.22 * bigru_probs
            + 0.30 * q_cand_sims
            + 0.20 * q_overlaps
            + 0.14 * q_precisions
            + 0.08 * overlaps
            + 0.06 * p_cand_sims
            + exact_q_bonus
        )

        # Önce hem soru hem bağlamda içerik kelimelerini VE en nadir (en ayırt edici) kelimeyi karşılayan adayları önceliklendir
        vocab_map = self.tfidf.vocabulary_
        idf_arr = self.tfidf.idf_
        anchor_word = max(
            query_content_words,
            key=lambda w: float(idf_arr[vocab_map[w]]) if w in vocab_map else 999.0,
        )
        anchor_matches = np.array([
            _content_overlap_ratio([anchor_word], self.search_texts[int(i)]) >= 0.99
            for i in top_indices
        ])

        min_required_overlap = 0.99 if len(query_content_words) <= 2 else 0.55
        full_q_eligible = np.where(
            anchor_matches & (overlaps >= min_required_overlap) & (q_overlaps >= min_required_overlap)
        )[0]
        anchor_overlap_eligible = np.where(anchor_matches & (overlaps >= min_required_overlap))[0]
        eligible_positions = (
            full_q_eligible if len(full_q_eligible) > 0 else anchor_overlap_eligible
        )
        if len(eligible_positions) > 0:
            eligible_order = eligible_positions[np.argsort(-rerank_scores[eligible_positions])]
            ineligible_mask = np.ones(len(top_indices), dtype=bool)
            ineligible_mask[eligible_positions] = False
            ineligible_positions = np.where(ineligible_mask)[0]
            ineligible_order = ineligible_positions[np.argsort(-rerank_scores[ineligible_positions])]
            order = np.concatenate([eligible_order, ineligible_order])
            has_sufficient_content = True
        else:
            order = np.argsort(-rerank_scores)
            has_sufficient_content = False

        best_pos = int(order[0])
        best_idx = int(top_indices[best_pos])
        best_record = self.records[best_idx]
        best_bigru_prob = float(bigru_probs[best_pos])
        best_overlap = float(overlaps[best_pos])
        best_tfidf = float(tfidf_sims[best_idx])
        best_q_sim = float(q_cand_sims[best_pos])

        is_confident = has_sufficient_content and (
            (best_bigru_prob >= 0.35 and best_tfidf >= 0.10)
            or (best_q_sim >= 0.55)
            or (best_tfidf >= 0.20)
            or (best_overlap >= 0.99 and best_tfidf >= 0.12)
        )

        # İlgili sorular (tekrarsız 3 adet; yalnızca içerik örtüşmesi olanlardan seç)
        related_questions: List[str] = []
        seen_q = {best_record["question"].strip().lower()}
        for pos in order[1:]:
            p_int = int(pos)
            if overlaps[p_int] < 0.45:
                continue
            rec = self.records[int(top_indices[p_int])]
            q_txt = rec["question"].strip()
            if q_txt.lower() not in seen_q and len(q_txt) >= 10:
                seen_q.add(q_txt.lower())
                related_questions.append(q_txt)
            if len(related_questions) >= 3:
                break

        raw_conf = float(min(0.99, 0.45 * best_bigru_prob + 0.35 * best_overlap + 0.20 * min(1.0, best_tfidf * 2.2)))
        if not is_confident:
            raw_conf = min(raw_conf * max(best_overlap, 0.2), 0.39)
        calibrated_conf = round(raw_conf, 4)
        return {
            "is_confident": bool(is_confident),
            "confidence": calibrated_conf,
            "tfidf_score": round(best_tfidf, 4),
            "content_overlap": round(best_overlap, 4),
            "best_match": {
                "id": best_record["id"],
                "source": best_record["source"],
                "topic": best_record["topic"],
                "matched_question": best_record["question"],
                "answer": best_record["answer"],
                "context": best_record["context"],
            },
            "related_questions": related_questions,
        }
