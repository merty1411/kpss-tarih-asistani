# KPSS Tarih Asistanı — Yerel Derin Öğrenme Tabanlı Eğitim ve Sınav Platformu

Üniversite **Derin Öğrenme** dersi dönem projesi kapsamında geliştirilmiş; **harici yapay zekâ API'si kullanmadan** tamamen yerel ortamda (Apple Silicon M2 8 GB RAM / MPS / CPU) çalışan **KPSS Tarih Eğitim Asistanı ve Sınav Platformu**dur.

- **Canlı Uygulama (Streamlit Cloud):** https://kpss-tarih-asistani.streamlit.app/
- **GitHub Deposu:** https://github.com/merty1411/kpss-tarih-asistani

> **Kesin Kısıt Uyumu:** Sistem OpenAI, Gemini, Claude veya Hugging Face Inference API'si kullanmaz. Tüm embedding, FAISS vektör araması, BM25, PyTorch BiGRU niyet sınıflandırma ve SQLite kalıcılık işlemleri yerel bilgisayarda çevrimdışı çalışır.

---

## 1. Veri Setleri, Lisanslar ve Bilgi Havuzu

Ham veriler `data_pipeline/prepare_datasets.py` ile temizlenip [data/unified_qa.json.gz](data/unified_qa.json.gz) (**22.333** kayıt) haline getirilmiş, ardından `data_pipeline/build_rag_index.py` ile cümle sınırlarına duyarlı örtüşen pasajlara bölünerek **11.180** tekilleştirilmiş bilgi parçası ([data/knowledge_chunks.json.gz](data/knowledge_chunks.json.gz) + [data/knowledge_index.faiss](data/knowledge_index.faiss)) oluşturulmuştur.

| Veri Seti | Kaynak | Doğrulanan Lisans | Ham Kayıt | Temiz Kullanılabilir |
| :--- | :--- | :--- | ---: | ---: |
| **TurHistQuAD** | `asparius/TurHistQuAD` / `okanvk` | **MIT License** | 15.551 | **6.208** |
| **Nutuk Q&A** | `erenfazlioglu/nutuk-soru-ve-cevaplar-veriseti` | **Apache 2.0** | 7.634 | **7.634** |
| **TQuAD** | `TQuad/turkish-nlp-qa-dataset` | Açık paylaşım *(ayrı LICENSE yok; TEKNOFEST 2018)* | 9.200 | **8.324** |
| **KPSS Müfredat & Sentez Havuzu** | `manual_kpss_qa.json` + `kpss_synthesis_qa.json` + `kpss_history.json` | Proje İçi (MEB/ÖSYM çerçevesi) | 167 | **167** |
| **KPSS Soru Bankası** | [data/questions.json](data/questions.json) *(8 ünite × 10 soru)* | Proje İçi | 80 | **80** |

---

## 2. Hibrit Mimari ve Akademik Değerlendirme

### A. Niyet Sınıflandırma (`PyTorch BiGRU`, `model/saved_model.pth`)
13 niyet sınıfı ve 937 Türkçe örnek (%70 / %15 / %15 ayrım, `mps`) üzerinde:
- **Test Doğruluğu:** `%81.56` | **Macro Precision:** `%82.99` | **Macro Recall:** `%81.63` | **Macro F1:** `%81.83`

### B. Üçlü Bilgi Getirme (Retrieval) Karşılaştırması (`model/evaluate_rag.py`)
Aynı **400** görülmemiş context-disjoint test sorusu (`GroupShuffleSplit`) üzerinde **11.180** bilgi parçası arasında:

| Mimari | Precision@1 | Precision@3 | Precision@5 | Recall@1 | Recall@3 | Recall@5 | MRR@5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TF-IDF + Cosine (Referans)** | %77.25 | %36.00 | %24.30 | %77.25 | %90.75 | %94.50 | 0.8408 |
| **PyTorch BiGRU Cross-Matcher** | %47.25 | %24.92 | %18.75 | %47.25 | %67.25 | %76.25 | 0.5806 |
| **Hibrit Yerel RAG (BM25 + E5-Small FAISS + RRF)** | **%82.75** | **%38.42** | **%25.60** | **%82.75** | **%93.75** | **%96.00** | **0.8818** |

- **Eşanlamlı İfade & KPSS İçi Tutarlılık:** `%100.0` (`10/10`)
- **Kapsam Dışı Çekimser Kalma Başarısı:** `%100.0` (`10/10`) | **Yanlış Cevap Oranı:** `%0.0`

---

## 3. Uygulama Özellikleri ve Klasör Yapısı

- **`app.py` (Ana Sayfa):** Kurumsal karşılama, çalışma özeti, son sohbetler ve hızlı erişim.
- **`pages/1_Chatbot.py` (Chatbot):** Neden-sonuç, karşılaştırma, kronoloji, konu anlatımı, favoriye ekleme ve testten aktarılan yanlış soru tartışma oturumları.
- **`pages/2_Testler.py` (Sınav Modülü):** Konu bazlı test ve Genel KPSS Denemesi, Önceki/Sonraki gezinme, cevapların korunması, Boş/Doğru/Yanlış raporu ve yanlış sorularda **"Chat'e Sor"** ile Chatbot'a tam bağlam aktarımı.
- **`pages/3_Konular.py`, `4_Istatistikler.py`, `5_Favoriler.py`, `6_Ayarlar.py`:** Konu anlatımları, akademik metrik grafikleri, SQLite favori soruları/notları ve sistem tercihleri.

---

## 4. Kurulum ve Çalıştırma

```bash
cd "kpss-chatbot"
.venv/bin/streamlit run app.py --server.port 8501 --server.address 127.0.0.1
```

### İndeks, Eğitim ve Test Komutları
```bash
.venv/bin/python data_pipeline/prepare_datasets.py
.venv/bin/python data_pipeline/build_rag_index.py
.venv/bin/python model/evaluate_rag.py
.venv/bin/pytest -v
```

> **Not:** `model/local_e5_small/` (`~466 MB`) GitHub'ın 100 MB dosya sınırı nedeniyle `.gitignore` ile hariç tutulur; yeni bir ortamda ilk çalıştırmada otomatik olarak yerel diske önbelleğe alınır ve ardından tamamen çevrimdışı çalışır.
