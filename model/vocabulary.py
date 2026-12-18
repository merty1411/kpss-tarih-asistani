"""
Türkçe metin ön işleme, tokenization, alt-kelime kök temsili, vocabulary oluşturma ve padding modülü.
"""

import re
from collections import Counter
from typing import Dict, List


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_IDX = 0
UNK_IDX = 1

# Türkçe büyük/küçük harf dönüşümü için güvenli eşleme
_TR_UPPER_TO_LOWER = str.maketrans({
    "İ": "i",
    "I": "ı",
    "Ş": "ş",
    "Ğ": "ğ",
    "Ü": "ü",
    "Ö": "ö",
    "Ç": "ç",
    "Â": "a",
    "Î": "i",
    "Û": "u",
})

_TR_FOLD_MAP = str.maketrans({
    "â": "a",
    "î": "i",
    "û": "u",
})


def turkish_lower(text: str) -> str:
    """Türkçe karakterleri bozmadan metni küçük harfe çevirir."""
    return text.translate(_TR_UPPER_TO_LOWER).lower().translate(_TR_FOLD_MAP)


def preprocess_turkish_text(text: str) -> List[str]:
    """
    Türkçe metni temizler, kesme işareti eklerini ayırır ve kelimelere (token) böler.
    Türkçenin eklemeli (agglutinative) yapısından dolayı 6+ harfli kelimelerde
    gövde paylaşımı sağlamak için 5 karakterlik alt-kelime kök öneki de eklenir.

    Örnek:
        "Osmanlı'nın kuruluşunu anlatır mısın?" ->
        ["osmanlı", "pfx:osman", "kuruluşunu", "pfx:kurul", "anlatır", "pfx:anlat", "mısın"]
    """
    if not text or not isinstance(text, str):
        return []

    cleaned = turkish_lower(text.strip())
    # Kesme işaretinden sonraki çekim eklerini ayır (ör. osmanlı'nın -> osmanlı)
    cleaned = re.sub(r"['’][a-zçğıöşü0-9]+", "", cleaned)
    # Türkçe harf ve rakam dışındaki karakterleri boşluğa çevir
    cleaned = re.sub(r"[^a-zçğıöşü0-9\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if not cleaned:
        return []

    tokens: List[str] = []
    for word in cleaned.split():
        tokens.append(word)
        if len(word) >= 6 and not word.isdigit():
            tokens.append(f"pfx:{word[:5]}")

    return tokens


class Vocabulary:
    """Eğitim verisinden kelime sözlüğü (vocabulary) oluşturan ve dizileri kodlayan sınıf."""

    def __init__(self, min_freq: int = 1, max_seq_len: int = 36):
        self.min_freq = min_freq
        self.max_seq_len = max_seq_len
        self.word2idx: Dict[str, int] = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
        self.idx2word: Dict[int, str] = {PAD_IDX: PAD_TOKEN, UNK_IDX: UNK_TOKEN}
        self.word_counts: Counter = Counter()

    def build_vocab(self, texts: List[str]) -> None:
        """Yalnızca eğitim cümlelerinden sözlük oluşturur (veri sızıntısını önler)."""
        self.word_counts = Counter()
        for text in texts:
            tokens = preprocess_turkish_text(text)
            self.word_counts.update(tokens)

        self.word2idx = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
        self.idx2word = {PAD_IDX: PAD_TOKEN, UNK_IDX: UNK_TOKEN}

        for word, freq in sorted(self.word_counts.items()):
            if freq >= self.min_freq and word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word

    def encode(self, text: str, max_len: int = None) -> List[int]:
        """Metni sabit uzunlukta (padded/truncated) indeks dizisine dönüştürür."""
        seq_len = max_len or self.max_seq_len
        tokens = preprocess_turkish_text(text)
        indices = [self.word2idx.get(tok, UNK_IDX) for tok in tokens[:seq_len]]
        if len(indices) < seq_len:
            indices.extend([PAD_IDX] * (seq_len - len(indices)))
        return indices

    def encode_batch(self, texts: List[str], max_len: int = None) -> List[List[int]]:
        """Birden fazla metni toplu olarak kodlar."""
        return [self.encode(t, max_len=max_len) for t in texts]

    def __len__(self) -> int:
        return len(self.word2idx)

    def to_dict(self) -> dict:
        """Kaydetme işlemi için sözlük durumunu serileştirir."""
        return {
            "min_freq": self.min_freq,
            "max_seq_len": self.max_seq_len,
            "word2idx": self.word2idx,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Vocabulary":
        """Serileştirilmiş sözlükten Vocabulary nesnesini yeniden kurar."""
        vocab = cls(
            min_freq=data.get("min_freq", 1),
            max_seq_len=data.get("max_seq_len", 36),
        )
        vocab.word2idx = dict(data["word2idx"])
        vocab.idx2word = {int(idx): word for word, idx in vocab.word2idx.items()}
        return vocab
