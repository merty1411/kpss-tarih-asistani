"""
KPSS Tarih Asistanı - Ana Sayfa (Kurumsal Akademik Portal)
"""

import streamlit as st

from backend.app_services import (
    get_services,
    init_session_defaults,
    load_data_cleaning_and_coverage,
    load_model_report,
    load_rag_evaluation_report,
)
from backend.ui_theme import apply_modern_theme, render_brand_sidebar


st.set_page_config(
    page_title="Ana Sayfa | KPSS Tarih Asistanı",
    layout="wide",
    initial_sidebar_state="auto",
)
apply_modern_theme()

db, quiz_service, _ = get_services()
init_session_defaults(db)
stats = quiz_service.get_statistics()
topics = quiz_service.get_topics()
intent_report = load_model_report()
rag_report = load_rag_evaluation_report()
cleaning_report, _ = load_data_cleaning_and_coverage()

with st.sidebar:
    render_brand_sidebar(stats=stats, db=db)

st.markdown(
    """
    <div class="kpss-hero-banner">
        <span class="kpss-hero-pill">YEREL DERİN ÖĞRENME &amp; HİBRİT RAG EĞİTİM PLATFORMU</span>
        <h1>KPSS Tarih Asistanı</h1>
        <p>
            Türkçe doğal dil işleme, yerel BiGRU modelleri ve 80 soruluk KPSS Tarih sınav modülüyle
            harici API kullanmadan ders çalışın, test çözün ve yanlışlarınızı asistanla inceleyin.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Hızlı başlangıç aksiyonları
a1, a2, a3, a4 = st.columns(4)
with a1:
    if st.button("Chatbot ile Çalış", type="primary", use_container_width=True):
        st.switch_page("pages/1_Chatbot.py")
with a2:
    if st.button("Test Çözmeye Başla", use_container_width=True):
        st.switch_page("pages/2_Testler.py")
with a3:
    if st.button("Konu Anlatımları", use_container_width=True):
        st.switch_page("pages/3_Konular.py")
with a4:
    if st.button("Akademik İstatistik & Model", use_container_width=True):
        st.switch_page("pages/4_Istatistikler.py")

st.markdown("### Çalışma İlerlemesi")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Çözülen Soru", stats["total_answered"])
m2.metric("Başarı Yüzdesi", f"%{stats['accuracy_percent']}")
m3.metric("Bugünkü Çalışma", stats["today_answered"])
m4.metric("Tekrar Bekleyen Yanlış", stats["unresolved_wrong_count"])

col_left, col_right = st.columns([1.05, 1.0], gap="medium")

with col_left:
    with st.container(border=True, height=285):
        st.markdown(
            "<div class='kpss-card-titlebar'>"
            "<span class='kpss-ctitle'>Hızlı Soru Başlat</span>"
            "<span class='kpss-card-tag'>Hibrit RAG</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.caption("Doğrudan Chatbot oturumunda yanıtlamak için örnek bir konu seçin:")
        starter_queries = [
            ("Osmanlı neden yıkıldı?", "Osmanlı Devleti'nin dağılma sebepleri nelerdir?"),
            ("Tanzimat ve Islahat farkı", "Tanzimat ve Islahat Fermanı arasındaki farklar nelerdir?"),
            ("Kurtuluş Savaşı kronolojisi", "Kurtuluş Savaşı kronolojisi nedir?"),
            ("Atatürk ilkeleri nelerdir?", "Atatürk ilkeleri nelerdir?"),
        ]
        sq_row1 = st.columns(2)
        for i in range(2):
            btn_lbl, full_q = starter_queries[i]
            with sq_row1[i]:
                if st.button(btn_lbl, key=f"home_q_{i}", use_container_width=True):
                    st.session_state.pending_chat_prompt = full_q
                    st.switch_page("pages/1_Chatbot.py")
        sq_row2 = st.columns(2)
        for i in range(2, 4):
            btn_lbl, full_q = starter_queries[i]
            with sq_row2[i - 2]:
                if st.button(btn_lbl, key=f"home_q_{i}", use_container_width=True):
                    st.session_state.pending_chat_prompt = full_q
                    st.switch_page("pages/1_Chatbot.py")

    with st.container(border=True, height=240):
        st.markdown(
            "<div class='kpss-card-titlebar'>"
            "<span class='kpss-ctitle'>Son Sohbetler</span>"
            "<span class='kpss-card-tag kpss-card-tag-teal'>SQLite Geçmişi</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        sessions = db.list_chat_sessions()[:2]
        if sessions:
            for s in sessions:
                s_col1, s_col2 = st.columns([3.2, 1])
                with s_col1:
                    st.markdown(f"**{s['title']}**")
                    st.caption(f"{s['message_count']} mesaj • {s['updated_at']}")
                with s_col2:
                    if st.button("Aç", key=f"open_sess_{s['session_id']}", use_container_width=True):
                        st.session_state.chat_session_id = s["session_id"]
                        st.switch_page("pages/1_Chatbot.py")
        else:
            st.info("Henüz kaydedilmiş bir sohbet bulunmuyor. Üstten hızlı bir soru başlatabilirsiniz.")

with col_right:
    with st.container(border=True, height=285):
        st.markdown(
            "<div class='kpss-card-titlebar'>"
            "<span class='kpss-ctitle'>KPSS Tarih Üniteleri</span>"
            "<span class='kpss-card-tag'>8 Ünite • 80 Soru</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        short_titles = {
            "islamiyet_oncesi": "İslamiyet Öncesi",
            "ilk_turk_islam": "İlk Türk-İslam",
            "osmanli_tarihi": "Osmanlı Tarihi",
            "osmanli_kultur_medeniyet": "Osmanlı Medeniyeti",
            "kurtulus_savasi": "Kurtuluş Savaşı",
            "ataturk_ilke_inkilap": "Atatürk İlkeleri",
            "cumhuriyet_donemi": "Cumhuriyet Dönemi",
            "cagdas_turk_dunya": "Çağdaş Türk Tarihi",
        }
        for row_idx in range(0, len(topics), 2):
            t_cols = st.columns(2)
            for col_offset in range(2):
                if row_idx + col_offset < len(topics):
                    topic = topics[row_idx + col_offset]
                    lbl = short_titles.get(topic["id"], topic["title"])
                    with t_cols[col_offset]:
                        if st.button(f"{lbl} ({topic['question_count']})", key=f"home_topic_{topic['id']}", use_container_width=True):
                            st.session_state.selected_topic_id = topic["id"]
                            st.switch_page("pages/3_Konular.py")

    with st.container(border=True, height=240):
        st.markdown(
            "<div class='kpss-card-titlebar'>"
            "<span class='kpss-ctitle'>Yerel Model Özeti</span>"
            "<span class='kpss-card-tag kpss-card-tag-amber'>API'siz • MPS/CPU</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        intent_acc = f"%{intent_report['metrics']['test_accuracy'] * 100:.2f}" if intent_report else "-"
        if rag_report:
            h_rag = rag_report["models"]["Hibrit RAG (BM25 + E5-Small FAISS + RRF)"]
            rag_stat = f"%{h_rag['recall_at_1'] * 100:.2f} / {h_rag['mrr_at_5']:.3f}"
            abs_stat = f"%{rag_report['abstention_and_consistency']['abstention_accuracy'] * 100:.1f}"
        else:
            rag_stat, abs_stat = "-", "-"
        rec_stat = f"{cleaning_report['total_unified_records']:,} / 11.180" if cleaning_report else "-"

        st.markdown(
            f"""
            <div class="kpss-mini-grid">
                <div class="kpss-mini-tile" style="background:#eff6ff;border-color:#bfdbfe;">
                    <div class="kpss-mt-lbl">BiGRU Niyet Doğruluğu</div>
                    <div class="kpss-mt-val">{intent_acc}</div>
                </div>
                <div class="kpss-mini-tile" style="background:#f0fdfa;border-color:#99f6e4;">
                    <div class="kpss-mt-lbl">Hibrit RAG Recall@1 / MRR</div>
                    <div class="kpss-mt-val">{rag_stat}</div>
                </div>
                <div class="kpss-mini-tile" style="background:#fffbeb;border-color:#fde68a;">
                    <div class="kpss-mt-lbl">Çekimser Kalma Başarısı</div>
                    <div class="kpss-mt-val">{abs_stat}</div>
                </div>
                <div class="kpss-mini-tile" style="background:#eef2ff;border-color:#c7d2fe;">
                    <div class="kpss-mt-lbl">Kayıt / Bilgi Parçası</div>
                    <div class="kpss-mt-val">{rec_stat}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
