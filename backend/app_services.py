"""
Streamlit Uygulaması İçin Önbellekli Servis Yöneticisi.

@st.cache_resource kullanarak PyTorch niyet sınıflandırma modelini,
PyTorch BiGRU Çapraz-Dikkat QA Eşleştirici modelini, SQLite veritabanı
bağlantısını ve KPSS servislerini uygulama boyunca yalnızca BİR KEZ yükler.
"""

import json
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from backend.chatbot_service import ChatbotService
from backend.quiz_service import QuizService
from database.db_manager import DatabaseManager
from model.rag_retriever import (
    EMBEDDINGS_PATH,
    FAISS_INDEX_PATH,
    KNOWLEDGE_CHUNKS_PATH,
    LOCAL_E5_DIR,
    HybridRAGRetriever,
)


@st.cache_resource(show_spinner="Yerel derin öğrenme modelleri ve KPSS bilgi indeksi yükleniyor...")
def get_services() -> Tuple[DatabaseManager, QuizService, ChatbotService]:
    """Modelleri ve servisleri tek seferde yükleyip önbelleğe alır."""
    if not config.MODEL_PATH.exists():
        from model.train import train_model
        train_model()

    if not LOCAL_E5_DIR.exists():
        from sentence_transformers import SentenceTransformer
        embedder = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")
        embedder.save(str(LOCAL_E5_DIR))

    if not KNOWLEDGE_CHUNKS_PATH.exists() or (not EMBEDDINGS_PATH.exists() and not FAISS_INDEX_PATH.exists()):
        from data_pipeline.build_rag_index import main as build_rag_main
        build_rag_main()

    db = DatabaseManager()
    quiz_service = QuizService(db=db)
    rag_retriever = HybridRAGRetriever()
    chatbot_service = ChatbotService(db=db, quiz_service=quiz_service, rag_retriever=rag_retriever)
    return db, quiz_service, chatbot_service


@st.cache_data(ttl=600)
def load_model_report() -> Optional[Dict]:
    """Niyet sınıflandırıcı değerlendirme JSON raporunu yükler."""
    if not config.TRAINING_RESULTS_PATH.exists():
        return None
    with open(config.TRAINING_RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(ttl=600)
def load_qa_evaluation_report() -> Optional[Dict]:
    """QA Eşleştirici ve TF-IDF karşılaştırma JSON raporunu yükler."""
    path = config.REPORTS_DIR / "qa_evaluation_results.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(ttl=600)
def load_rag_evaluation_report() -> Optional[Dict]:
    """Hibrit RAG, BiGRU ve TF-IDF karşılaştırma ile çekimser kalma raporunu yükler."""
    path = config.REPORTS_DIR / "rag_evaluation_results.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(ttl=600)
def load_data_cleaning_and_coverage() -> Tuple[Optional[Dict], Optional[Dict]]:
    """Veri temizleme ve 14 KPSS konu kapsamı raporlarını yükler."""
    c_path = config.REPORTS_DIR / "data_cleaning_report.json"
    v_path = config.REPORTS_DIR / "topic_coverage_report.json"
    c_data = json.loads(c_path.read_text(encoding="utf-8")) if c_path.exists() else None
    v_data = json.loads(v_path.read_text(encoding="utf-8")) if v_path.exists() else None
    return c_data, v_data


def init_session_defaults(db: DatabaseManager) -> None:
    """Tüm Streamlit sayfaları için temel session_state değişkenlerini başlatır."""
    if "chat_session_id" not in st.session_state:
        sessions = db.list_chat_sessions()
        if sessions:
            st.session_state.chat_session_id = sessions[0]["session_id"]
        else:
            st.session_state.chat_session_id = "kpss-sohbet-1"
            db.ensure_chat_session(st.session_state.chat_session_id, title="KPSS Çalışma Oturumu")

    if "pending_chat_prompt" not in st.session_state:
        st.session_state.pending_chat_prompt = None

    if "selected_topic_id" not in st.session_state:
        st.session_state.selected_topic_id = "osmanli_tarihi"

    if "quiz_topic_filter" not in st.session_state:
        st.session_state.quiz_topic_filter = "all"

    if "quiz_wrong_only" not in st.session_state:
        st.session_state.quiz_wrong_only = False
