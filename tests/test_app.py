"""
KPSS Derin Öğrenme Tabanlı Eğitim Asistanı - Kapsamlı Uçtan Uca Test Paketi.
"""

import gzip
import json
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from backend.chatbot_service import ChatbotService
from backend.quiz_service import QuizService
from database.db_manager import DatabaseManager
from model.predict import IntentPredictor
from model.qa_predictor import QASemanticPredictor
from model.rag_retriever import (
    EMBEDDINGS_PATH,
    FAISS_INDEX_PATH,
    KNOWLEDGE_CHUNKS_PATH,
    HybridRAGRetriever,
)
from model.vocabulary import preprocess_turkish_text


def test_turkish_preprocessing():
    tokens = preprocess_turkish_text("Osmanlı'nın kuruluşunu anlatır mısın?")
    assert "osmanlı" in tokens
    assert "kuruluşunu" in tokens
    assert "pfx:osman" in tokens
    assert "pfx:kurul" in tokens


def test_unified_dataset_and_reports_exist():
    with open(config.INTENTS_PATH, "r", encoding="utf-8") as f:
        intents = json.load(f)["intents"]
    assert len(intents) >= 12
    assert sum(len(i["patterns"]) for i in intents) >= 500

    unified_path = config.DATA_DIR / "unified_qa.json.gz"
    assert unified_path.exists()
    with gzip.open(unified_path, "rt", encoding="utf-8") as f:
        records = json.load(f)
    assert len(records) > 20000
    assert {"id", "source", "topic", "question", "context", "answer"}.issubset(records[0].keys())

    assert config.MODEL_PATH.exists()
    assert (config.MODEL_DIR / "qa_matcher.pth").exists()
    assert KNOWLEDGE_CHUNKS_PATH.exists()
    assert EMBEDDINGS_PATH.exists() or FAISS_INDEX_PATH.exists()
    assert config.TRAINING_RESULTS_PATH.exists()
    assert (config.REPORTS_DIR / "qa_evaluation_results.json").exists()
    assert (config.REPORTS_DIR / "rag_evaluation_results.json").exists()
    assert (config.REPORTS_DIR / "data_cleaning_report.json").exists()
    assert (config.REPORTS_DIR / "topic_coverage_report.json").exists()

    with open(config.QUESTIONS_PATH, "r", encoding="utf-8") as fq:
        assert len(json.load(fq)["questions"]) >= 80


def test_pytorch_models_inference():
    intent_pred = IntentPredictor()
    assert intent_pred.predict("Bu konudan soru sor")["intent"] == "test_isteme"
    assert intent_pred.predict("İpucu verir misin?")["intent"] == "ipucu_isteme"

    rag = HybridRAGRetriever()
    res = rag.retrieve("Tanzimat Fermanı nedir?")
    assert res["best_match"] is not None
    assert res["is_confident"] is True
    assert res["confidence"] > 0.5


def test_quiz_flow_and_wrong_question_tracking(tmp_path):
    db = DatabaseManager(db_path=tmp_path / "test_quiz.db")
    qs = QuizService(db=db)

    assert len(qs.get_topics()) == 8
    osmanli_qs = qs.get_questions(topic_id="osmanli_tarihi")
    assert len(osmanli_qs) == 10

    wrong_res = qs.submit_answer(11, "B", session_id="pytest")
    assert wrong_res["is_correct"] is False
    assert wrong_res["correct_answer"] == "A"
    assert wrong_res["stats"]["unresolved_wrong_count"] == 1

    right_res = qs.submit_answer(11, "A", session_id="pytest")
    assert right_res["is_correct"] is True
    assert right_res["stats"]["unresolved_wrong_count"] == 0


def test_chatbot_section5_questions_and_multiturn(tmp_path):
    db = DatabaseManager(db_path=tmp_path / "test_chat.db")
    qs = QuizService(db=db)
    cb = ChatbotService(db=db, quiz_service=qs)

    sid = "pytest-sec5"
    sample_questions = [
        "Osmanlı Devleti nasıl kuruldu?",
        "İlk Türk devletleri hangileridir?",
        "Tanzimat Fermanı nedir?",
        "Mondros Ateşkes Antlaşması'nın sonuçları nelerdir?",
        "Cumhuriyet ne zaman ilan edildi?",
        "Atatürk ilkeleri nelerdir?",
    ]
    for q in sample_questions:
        res = cb.process_message(sid, q)
        assert res["reply"]
        assert res["topic"]
        assert res["source"]
        assert res["confidence"] > 0.35

    r_osmanli = cb.process_message(sid, "Osmanlı Devleti nasıl kuruldu?")
    assert "Söğüt" in r_osmanli["reply"]

    r_ilteris = cb.process_message(sid, "İlteriş kağan kimdir")
    assert "Kutluk" in r_ilteris["reply"] or "Göktürk" in r_ilteris["reply"]

    r_orhun = cb.process_message(sid, "Orhun yazıtları")
    assert "Göktürk" in r_orhun["reply"] or "Orhun" in r_orhun["reply"]

    r_fetih = cb.process_message(sid, "istanbul ne zaman feth edildi")
    assert "1453" in r_fetih["reply"]

    r_bilge = cb.process_message(sid, "bilge kağan kimdir")
    assert "Bilge Kağan" in r_bilge["reply"] or "Göktürk" in r_bilge["reply"]

    r_tbmm = cb.process_message(sid, "tbmm ne zaman açıldı")
    assert "1920" in r_tbmm["reply"]

    r_tevhid = cb.process_message(sid, "tevhid-i tedrisat nedir")
    assert "1924" in r_tevhid["reply"] or "Tevhid-i Tedrisat" in r_tevhid["reply"]

    r_ilk_pad = cb.process_message(sid, "ilk padişah")
    assert "Osman" in r_ilk_pad["reply"]

    r_baskent = cb.process_message(sid, "osmanlının başkenti")
    assert "Bursa" in r_baskent["reply"] or "İstanbul" in r_baskent["reply"] or "Söğüt" in r_baskent["reply"]

    r_kutahya = cb.process_message(sid, "Kütahya Eskişehir savaşı kimlerle yapıldı")
    assert "Yunanistan" in r_kutahya["reply"]

    # Veri setinde hiç bulunmayan hayali bir kişi sorulduğunda uydurma cevap üretmemeli
    unknown_person = cb.process_message(sid, "Zorbulunmaz Kağan kimdir?")
    assert unknown_person["topic"] in {"Düşük Güven / Netleştirme", "Kapsam Dışı"}

    # Kapsam dışı soru kontrolü
    oos = cb.process_message(sid, "Bugün İstanbul'da hava yağmurlu mu?")
    assert oos["topic"] in {"Kapsam Dışı", "Düşük Güven / Netleştirme"}

    # Quiz akışı
    q_ask = cb.process_message(sid, "Bu konudan soru sor.")
    assert q_ask["question_card"] is not None
    hint = cb.process_message(sid, "İpucu verir misin?")
    assert "İpucu" in hint["reply"]
    grade = cb.process_message(sid, "A")
    assert grade["intent"] == "cevap_kontrolu"


def test_wrong_question_chatbot_discussion(tmp_path):
    db = DatabaseManager(db_path=tmp_path / "test_discuss.db")
    qs = QuizService(db=db)
    cb = ChatbotService(db=db, quiz_service=qs)

    # Soru 11: doğru cevap A (Söğüt). Kullanıcı yanlışlıkla B (İstanbul) seçsin:
    disc_sid = "discuss-q11"
    dc = cb.start_question_discussion(disc_sid, question_id=11, selected_answer="B")
    assert dc["selected_answer"] == "B"
    assert dc["correct_answer"] == "A"

    # Açılış mesajı SQLite'a eklenmiş olmalı
    msgs = db.get_chat_messages(disc_sid)
    assert len(msgs) == 1
    assert "İstanbul" in msgs[0]["content"] or "B)" in msgs[0]["content"]

    # Kullanıcı neden B'nin yanlış olduğunu sorar
    r_why = cb.process_message(disc_sid, "Neden B şıkkı yanlış?")
    assert "B)" in r_why["reply"]
    assert "Söğüt" in r_why["reply"]

    # Kullanıcı tüm şıkları tartışır
    r_opts = cb.process_message(disc_sid, "Diğer şıklar ne anlama geliyor?")
    assert "A)" in r_opts["reply"] and "B)" in r_opts["reply"] and "E)" in r_opts["reply"]

    # Kullanıcı detaylı açıklama ister
    r_det = cb.process_message(disc_sid, "Doğru cevabı detaylı açıklar mısın?")
    assert "Osmanlı" in r_det["reply"]

    # Soru #6 (Talas Savaşı vs A: Dandanakan Savaşı) tartışmasında şık ve fark soruları
    disc6 = "discuss-q6"
    cb.start_question_discussion(disc6, question_id=6, selected_answer="A")
    r_diff = cb.process_message(disc6, "Aralarındaki fark ne?")
    assert "Dandanakan" in r_diff["reply"] and "Talas" in r_diff["reply"]
    r_kpss = cb.process_message(disc6, "KPSS'de nasıl sorulur?")
    assert "ÖSYM" in r_kpss["reply"] or "KPSS" in r_kpss["reply"]
    r_dan = cb.process_message(disc6, "Dandanakan savaşı neydi")
    assert "1040" in r_dan["reply"] or "Büyük Selçuklu" in r_dan["reply"]
    assert "Şah İsmail" not in r_dan["reply"]


def test_chatbot_paraphrases_comparisons_and_chronology(tmp_path):
    db = DatabaseManager(db_path=tmp_path / "test_rag_chat.db")
    qs = QuizService(db=db)
    cb = ChatbotService(db=db, quiz_service=qs)

    sid = "rag-consistency"
    # Aynı sorunun 3 farklı ifadesi tutarlı bilgi vermeli
    for phrase in [
        "Osmanlı neden yıkıldı?",
        "Osmanlı Devleti'nin dağılma sebepleri neler?",
        "Osmanlı'nın çöküşüne neden olan faktörler nelerdir?",
    ]:
        r = cb.process_message(sid, phrase)
        assert r["is_confident"] is True
        assert "Milliyetçilik" in r["reply"] or "Fransız İhtilali" in r["reply"] or "dağılma" in r["reply"].lower()

    # Karşılaştırma ve kronoloji
    r_cmp = cb.process_message(sid, "Tanzimat ve Islahat Fermanı arasındaki farklar nelerdir?")
    assert "1839" in r_cmp["reply"] and "1856" in r_cmp["reply"]

    r_chr = cb.process_message(sid, "Kurtuluş Savaşı kronolojisi nedir?")
    assert "1919" in r_chr["reply"] and "1922" in r_chr["reply"]

    # Hayali/kapsam dışı sorularda çekimser kalma
    for ood_q in ["Napolyon Waterloo savaşında nasıl yenildi?", "Kuantum mekaniği nedir?"]:
        r_ood = cb.process_message(sid, ood_q)
        assert r_ood["topic"] in {"Düşük Güven / Netleştirme", "Kapsam Dışı"}


def test_favorites_and_settings_persistence(tmp_path):
    db = DatabaseManager(db_path=tmp_path / "test_fav.db")
    db.add_favorite("question", "quiz_q_1", "Soru #1", "İçerik", "İslamiyet Öncesi")
    assert db.is_favorite("quiz_q_1") is True
    assert len(db.list_favorites("question")) == 1
    db.remove_favorite("quiz_q_1")
    assert db.is_favorite("quiz_q_1") is False

    db.set_setting("deneme_soru_sayisi", "30")
    assert db.get_setting("deneme_soru_sayisi", "20") == "30"


def test_streamlit_multipage_renders_and_exam_flow():
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=35)
    at.run()
    assert not at.exception, f"app.py hata verdi: {at.exception}"

    for page_file in [
        "pages/1_Chatbot.py",
        "pages/2_Testler.py",
        "pages/3_Konular.py",
        "pages/4_Istatistikler.py",
        "pages/5_Favoriler.py",
        "pages/6_Ayarlar.py",
    ]:
        at.switch_page(page_file)
        at.run()
        assert not at.exception, f"{page_file} hata verdi: {at.exception}"

    # Sınav Modu uçtan uca kontrol: Soru 1'i işaretle -> Sonraki -> Önceki (seçim korunmalı) -> Bitir -> Chat'e Sor
    at.switch_page("pages/2_Testler.py")
    at.run()
    at.radio[0].set_value("B")
    at.run()
    [b.click() for b in at.button if "Sonraki Soru" in b.label][0].run()
    assert not at.exception
    [b.click() for b in at.button if "Önceki Soru" in b.label][0].run()
    assert not at.exception
    assert at.radio[0].value == "B"
    [b.click() for b in at.button if "Testi Bitir" in b.label][0].run()
    assert not at.exception
    # Test sonucu metrikleri (Doğru, Yanlış, Boş, Başarı Yüzdesi) görünmeli
    metric_labels = {m.label for m in at.metric}
    assert {"Doğru", "Yanlış", "Boş", "Başarı Yüzdesi"}.issubset(metric_labels)
    # Yanlış soruda "Chat'e Sor" butonu ile Chatbot'a geçiş
    ask_btns = [b for b in at.button if b.label == "Chat'e Sor"]
    assert len(ask_btns) >= 1
    ask_btns[0].click().run()
    assert not at.exception
    assert len(at.chat_message) >= 1
    assert len(at.chat_input) == 1
