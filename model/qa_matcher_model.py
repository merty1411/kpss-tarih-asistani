"""
PyTorch BiGRU Çapraz-Dikkat (Cross-Attention) Tabanlı Soru-Cevap Eşleştirme Modeli.

Mimari Akışı:
1. Embedding Katmanı (padding_idx=0) + Dropout
2. Paylaşımlı Çift Yönlü GRU (BiGRU) Metin Kodlayıcı (Soru & Aday Cevap/Bağlam)
3. Soru-Aday Çapraz Dikkat Hizalaması (Cross-Attention Alignment)
4. Etkileşim Katmanı [Q, Q_aligned, |Q - Q_aligned|, Q * Q_aligned]
5. Karşılaştırma BiGRU Katmanı + Maskeli Ortalama/Maksimum Havuzlama
6. Tam Bağlantılı (Fully Connected) Sınıflandırıcı -> Sigmoid Güven Skoru
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticQACrossMatcher(nn.Module):
    """Soru ve aday cevap/bağlam çiftinin anlamsal eşleşme olasılığını öğrenen PyTorch BiGRU modeli."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        hidden_dim: int = 64,
        dropout: float = 0.35,
        arch: str = "gru",
        bidirectional: bool = True,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout
        self.arch = arch.lower()
        self.bidirectional = bidirectional
        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_idx,
        )
        self.embed_dropout = nn.Dropout(dropout * 0.7)

        rnn_cls = nn.LSTM if self.arch == "lstm" else nn.GRU
        self.encoder = rnn_cls(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=bidirectional,
        )

        enc_dim = hidden_dim * (2 if bidirectional else 1)

        # Çapraz etkileşim projeksiyonu: [q, q_align, |q - q_align|, q * q_align]
        self.inter_proj = nn.Sequential(
            nn.Linear(enc_dim * 4, enc_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.compare_rnn = rnn_cls(
            input_size=enc_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=bidirectional,
        )

        # Karşılaştırma havuzlamaları (Q tarafı mean+max + P tarafı mean+max + kosinüs benzerlik)
        cls_in_dim = enc_dim * 4 + 1
        self.classifier = nn.Sequential(
            nn.LayerNorm(cls_in_dim),
            nn.Dropout(dropout),
            nn.Linear(cls_in_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.6),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        question_ids: torch.Tensor,
        passage_ids: torch.Tensor,
    ) -> torch.Tensor:
        """(question_ids, passage_ids) çiftleri için eşleşme skoru (logit) döndürür."""
        q_mask = (question_ids != self.pad_idx)  # (B, Lq)
        p_mask = (passage_ids != self.pad_idx)   # (B, Lp)

        q_emb = self.embed_dropout(self.embedding(question_ids))
        p_emb = self.embed_dropout(self.embedding(passage_ids))

        q_enc, _ = self.encoder(q_emb)  # (B, Lq, D)
        p_enc, _ = self.encoder(p_emb)  # (B, Lp, D)

        d = q_enc.size(-1)
        # Çapraz dikkat skorları: (B, Lq, Lp)
        sim_scores = torch.bmm(q_enc, p_enc.transpose(1, 2)) / math.sqrt(d)

        # Q -> P hizalama
        sim_qp = sim_scores.masked_fill(~p_mask.unsqueeze(1), -1e9)
        attn_qp = F.softmax(sim_qp, dim=-1)
        q_aligned = torch.bmm(attn_qp, p_enc)  # (B, Lq, D)

        # P -> Q hizalama
        sim_pq = sim_scores.transpose(1, 2).masked_fill(~q_mask.unsqueeze(1), -1e9)
        attn_pq = F.softmax(sim_pq, dim=-1)
        p_aligned = torch.bmm(attn_pq, q_enc)  # (B, Lp, D)

        q_inter = self.inter_proj(
            torch.cat([q_enc, q_aligned, torch.abs(q_enc - q_aligned), q_enc * q_aligned], dim=-1)
        )
        p_inter = self.inter_proj(
            torch.cat([p_enc, p_aligned, torch.abs(p_enc - p_aligned), p_enc * p_aligned], dim=-1)
        )

        q_cmp, _ = self.compare_rnn(q_inter)
        p_cmp, _ = self.compare_rnn(p_inter)

        q_m = q_mask.unsqueeze(-1).float()
        p_m = p_mask.unsqueeze(-1).float()

        q_mean = (q_cmp * q_m).sum(dim=1) / q_m.sum(dim=1).clamp(min=1.0)
        q_max = q_cmp.masked_fill(~q_mask.unsqueeze(-1), -1e9).max(dim=1).values

        p_mean = (p_cmp * p_m).sum(dim=1) / p_m.sum(dim=1).clamp(min=1.0)
        p_max = p_cmp.masked_fill(~p_mask.unsqueeze(-1), -1e9).max(dim=1).values

        # Kodlayıcı global kosinüs benzerliği
        q_glob = F.normalize((q_enc * q_m).sum(dim=1) / q_m.sum(dim=1).clamp(min=1.0), p=2, dim=-1)
        p_glob = F.normalize((p_enc * p_m).sum(dim=1) / p_m.sum(dim=1).clamp(min=1.0), p=2, dim=-1)
        cos_feat = (q_glob * p_glob).sum(dim=-1, keepdim=True)

        features = torch.cat([q_mean, q_max, p_mean, p_max, cos_feat], dim=-1)
        return self.classifier(features).squeeze(-1)

    def predict_proba(
        self,
        question_ids: torch.Tensor,
        passage_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Eşleşme olasılığını [0, 1] aralığında döndürür."""
        return torch.sigmoid(self.forward(question_ids, passage_ids))
