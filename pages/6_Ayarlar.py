"""
KPSS Tarih Asistanı - Ayarlar ve Sistem Bilgisi Sayfası
"""

import streamlit as st

import config
from backend.app_services import get_services, init_session_defaults
from backend.ui_theme import apply_modern_theme, render_brand_sidebar


st.set_page_config(
    page_title="Ayarlar | KPSS Tarih Asistanı",
    layout="wide",
    initial_sidebar_state="auto",
)
apply_modern_theme()

db, quiz_service, _ = get_services()
init_session_defaults(db)
stats = quiz_service.get_statistics()

with st.sidebar:
    render_brand_sidebar(stats=stats, db=db)

st.markdown(
    """
    <div class="kpss-page-header">
        <h1>Ayarlar ve Sistem Yönetimi</h1>
        <p>Sınav tercihleri, yerel model/donanım durumu ve çalışma geçmişi yönetimi.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

col_pref, col_sys = st.columns([1.2, 1])

with col_pref:
    with st.container(border=True):
        st.subheader("Çalışma ve Sınav Tercihleri")
        mode_opts = ["Sınav Modu (Sonunda Değerlendir)", "Çalışma Modu (Anında Kontrol)"]
        cur_mode = db.get_setting("default_test_mode", mode_opts[0])
        mode_idx = mode_opts.index(cur_mode) if cur_mode in mode_opts else 0

        new_mode = st.selectbox("Varsayılan Test Değerlendirme Modu", options=mode_opts, index=mode_idx)
        cur_deneme = int(db.get_setting("deneme_soru_sayisi", "20"))
        new_deneme = st.slider("Genel KPSS Denemesi Soru Sayısı", min_value=10, max_value=40, step=5, value=cur_deneme)

        if st.button("Tercihleri Kaydet", type="primary"):
            db.set_setting("default_test_mode", new_mode)
            db.set_setting("deneme_soru_sayisi", str(new_deneme))
            st.session_state.exam_mode = new_mode
            st.session_state.exam_filter_sig = None
            st.success("Çalışma tercihleri kaydedildi.")

    with st.container(border=True):
        st.subheader("Veri Yönetimi")
        st.caption("Yanlış soru havuzunu, test ilerlemesini veya sohbet geçmişini temizleyebilirsiniz.")
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Test Geçmişini Sıfırla", use_container_width=True):
                db.reset_quiz_progress()
                st.session_state.exam_filter_sig = None
                st.success("Test çözüm geçmişi ve yanlış soru havuzu sıfırlandı.")
        with b2:
            if st.button("Tüm Kullanıcı Verilerini Temizle", use_container_width=True):
                db.clear_all_user_data()
                st.session_state.exam_filter_sig = None
                st.session_state.chat_session_id = "kpss-sohbet-1"
                db.ensure_chat_session("kpss-sohbet-1", title="KPSS Çalışma Oturumu")
                st.success("Sohbet, test geçmişi ve favoriler sıfırlandı.")

with col_sys:
    with st.container(border=True):
        st.subheader("Yerel Sistem ve API Kısıtı Durumu")
        dev = config.get_device()
        st.write(f"- **Çalışma Cihazı:** `{dev.type.upper()}` (Apple Silicon MPS / CPU)")
        st.write("- **Harici AI API Kullanımı:** **Yok (0 dış istek — Tamamen Yerel)**")
        st.write("- **Niyet Sınıflandırma Modeli:** `PyTorch BiGRU` (`model/saved_model.pth`)")
        st.write("- **Anlamsal Getirme Motoru:** `BM25 + multilingual-e5-small (FAISS)` (yerel önbellek)")
        st.write(f"- **Veritabanı Yolu:** `database/kpss_assistant.db`")
        if st.button("Akademik Değerlendirme Raporunu Aç", use_container_width=True):
            st.switch_page("pages/4_Istatistikler.py")
