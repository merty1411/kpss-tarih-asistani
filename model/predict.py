"""
Eğitilmiş PyTorch Modeli ile Gerçek Zamanlı Niyet Tahmini (Inference) Modülü.
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from model.chatbot_model import IntentClassifier
from model.vocabulary import Vocabulary, preprocess_turkish_text


class IntentPredictor:
    """Eğitilmiş saved_model.pth kontrol noktasını yükleyerek niyet tahmini yapar."""

    def __init__(self, model_path: Optional[Path] = None):
        self.model_path = Path(model_path or config.MODEL_PATH)
        self.device = config.get_device()
        self.model: Optional[IntentClassifier] = None
        self.vocab: Optional[Vocabulary] = None
        self.idx2label: Dict[int, str] = {}
        self.arch_config: Dict = {}
        self._load_checkpoint()

    def _load_checkpoint(self) -> None:
        """Model ağırlıklarını, sözlüğü ve etiket eşlemelerini yükler."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Eğitilmiş model dosyası bulunamadı: {self.model_path}. "
                "Önce `python model/train.py` çalıştırın."
            )

        checkpoint = torch.load(self.model_path, map_location="cpu", weights_only=False)
        self.vocab = Vocabulary.from_dict(checkpoint["vocab"])
        self.idx2label = {int(k): v for k, v in checkpoint["idx2label"].items()}
        self.arch_config = checkpoint["arch_config"]

        self.model = IntentClassifier(**self.arch_config).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def predict(self, text: str, top_k: int = 3) -> Dict:
        """
        Kullanıcı mesajı için niyet sınıfını ve güven skorunu tahmin eder.

        Döndürür:
            intent: En yüksek olasılıklı niyet etiketi
            confidence: Softmax güven skoru (0-1)
            is_confident: Eşik değeri geçip geçmediği
            top_predictions: İlk k tahmin ve olasılıkları
            tokens: Ön işlemeden geçen token listesi
        """
        tokens = preprocess_turkish_text(text)
        if not tokens:
            return {
                "intent": "bilinmeyen_soru",
                "confidence": 0.0,
                "is_confident": False,
                "top_predictions": [],
                "tokens": [],
            }

        encoded = torch.tensor([self.vocab.encode(text)], dtype=torch.long).to(self.device)
        with torch.no_grad():
            probs = self.model.predict_proba(encoded).squeeze(0).cpu()

        k = min(top_k, len(self.idx2label))
        top_probs, top_indices = torch.topk(probs, k=k)

        top_predictions: List[Dict] = []
        for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
            top_predictions.append({
                "intent": self.idx2label[idx],
                "confidence": round(float(prob), 4),
            })

        best = top_predictions[0]
        return {
            "intent": best["intent"],
            "confidence": best["confidence"],
            "is_confident": best["confidence"] >= config.CONFIDENCE_THRESHOLD,
            "top_predictions": top_predictions,
            "tokens": tokens,
        }


if __name__ == "__main__":
    predictor = IntentPredictor()
    samples = [
        "Merhaba, bugün Osmanlı çalışalım mı?",
        "Osmanlı Devleti nasıl kuruldu?",
        "Bunu biraz daha açıklar mısın?",
        "Bu konudan soru sor",
        "İpucu verir misin?",
        "Bugün hava nasıl olacak?",
    ]
    for msg in samples:
        res = predictor.predict(msg)
        print(f"Mesaj: {msg}\n  -> {res['intent']} (güven={res['confidence']:.4f}, top={res['top_predictions']})")
