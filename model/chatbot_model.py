"""
PyTorch tabanlı LSTM / GRU Niyet Sınıflandırma (Intent Classification) Modeli.

Mimari Akışı:
1. Embedding Katmanı (padding_idx=0)
2. Embedding Dropout
3. Çok Katmanlı Çift Yönlü GRU veya LSTM Katmanı
4. Maskeli Ortalama + Maksimum Havuzlama (Masked Mean + Max Pooling)
5. Dropout + Tam Bağlantılı (Fully Connected) Katman
6. Çıkarım sırasında Softmax ile olasılık dağılımı
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class IntentClassifier(nn.Module):
    """KPSS Türkçe chatbot mesajları için LSTM/GRU tabanlı niyet sınıflandırıcı."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int = 2,
        dropout: float = 0.35,
        arch: str = "gru",
        bidirectional: bool = True,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.dropout_rate = dropout
        self.arch = arch.lower()
        self.bidirectional = bidirectional
        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_idx,
        )
        self.embed_dropout = nn.Dropout(dropout * 0.6)

        rnn_dropout = dropout if num_layers > 1 else 0.0
        rnn_cls = nn.LSTM if self.arch == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=rnn_dropout,
            bidirectional=bidirectional,
        )

        rnn_out_dim = hidden_dim * (2 if bidirectional else 1)
        # Ortalama ve maksimum havuzlama birleştirilerek cümlenin hem genel anlamı hem anahtar kelimeleri yakalanır
        pooled_dim = rnn_out_dim * 2
        self.layer_norm = nn.LayerNorm(pooled_dim)
        self.fc_hidden = nn.Linear(pooled_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(hidden_dim, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """İleri yayılım: ham sınıf skorlarını (logits) döndürür."""
        # mask: gerçek tokenlar için 1, <PAD> için 0
        mask = (input_ids != self.pad_idx).unsqueeze(-1).float()  # (B, T, 1)

        embedded = self.embed_dropout(self.embedding(input_ids))  # (B, T, E)
        rnn_out, _ = self.rnn(embedded)  # (B, T, H*dirs)

        # Maskeli ortalama havuzlama
        masked_out = rnn_out * mask
        lengths = mask.sum(dim=1).clamp(min=1.0)
        mean_pool = masked_out.sum(dim=1) / lengths

        # Maskeli maksimum havuzlama (pad pozisyonlarını -1e9 ile maskele)
        max_masked = rnn_out.masked_fill(mask == 0, -1e9)
        max_pool = max_masked.max(dim=1).values

        features = torch.cat([mean_pool, max_pool], dim=-1)
        features = self.layer_norm(features)
        features = self.dropout(F.gelu(self.fc_hidden(features)))
        logits = self.fc_out(features)
        return logits

    def predict_proba(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Softmax uygulayarak sınıf olasılıklarını döndürür."""
        logits = self.forward(input_ids)
        return F.softmax(logits, dim=-1)
