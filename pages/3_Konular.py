"""
KPSS Tarih Konu Anlatımları Sayfası (Streamlit)
"""

import streamlit as st

from backend.app_services import get_services, init_session_defaults
from backend.ui_theme import apply_modern_theme, render_brand_sidebar


st.set_page_config(
    page_title="Konular | KPSS Tarih Asistanı",
    layout="wide",
    initial_sidebar_state="auto",
)
apply_modern_theme()

db, quiz_service, _ = get_services()
init_session_defaults(db)

with st.sidebar:
    render_brand_sidebar(stats=quiz_service.get_statistics(), db=db)

topics = quiz_service.get_topics()
kb_meta = quiz_service.get_kb_metadata()
topic_map = {t["id"]: t for t in topics}
topic_ids = list(topic_map.keys())

st.markdown(
    """
    <div class="kpss-page-header">
        <h1>KPSS Tarih Konu Anlatımları</h1>
        <p>8 temel KPSS Tarih ünitesi için özetler, sınav ipuçları ve ilgili testlere hızlı geçiş.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

default_idx = topic_ids.index(st.session_state.selected_topic_id) if st.session_state.selected_topic_id in topic_ids else 0

selected_id = st.selectbox(
    "Ünite Seçin",
    options=topic_ids,
    index=default_idx,
    format_func=lambda tid: f"{topic_map[tid]['title']} ({topic_map[tid]['question_count']} Soru)",
)
st.session_state.selected_topic_id = selected_id
topic = topic_map[selected_id]

with st.container(border=True):
    col_head, col_actions = st.columns([2, 1])
    with col_head:
        st.subheader(topic["title"])
        st.caption(f"{topic['question_count']} Soru • {len(topic.get('subtopics', []))} Alt Başlık")
    with col_actions:
        a1, a2 = st.columns(2)
        with a1:
            if st.button("Testini Çöz", type="primary", use_container_width=True):
                st.session_state.exam_type = "Konu Bazlı Test"
                st.session_state.quiz_topic_filter = topic["id"]
                st.session_state.exam_filter_sig = None
                st.switch_page("pages/2_Testler.py")
        with a2:
            if st.button("Chatbot'a Sor", use_container_width=True):
                st.session_state.pending_chat_prompt = f"{topic['title']} konusunu özetler misin?"
                st.switch_page("pages/1_Chatbot.py")

    st.markdown("**Genel Özet**")
    st.info(topic["summary"])

    st.markdown("**Ayrıntılı Anlatım**")
    st.write(topic["detailed_explanation"])

    st.markdown("**Sınav İçin Kritik Noktalar**")
    for kp in topic.get("key_points", []):
        st.markdown(f"- {kp}")

st.markdown("### Alt Başlıklar")
for sub in topic.get("subtopics", []):
    with st.expander(sub["title"], expanded=True):
        st.markdown(f"**Özet:** {sub['summary']}")
        st.write(sub["detailed_explanation"])

with st.expander("Kaynaklar ve Bilgi Havuzu Sınırları"):
    st.markdown("**Kaynak Çerçevesi**")
    for src in kb_meta.get("sources", []):
        st.markdown(f"- {src}")
    st.markdown("**Sınırlar ve Akademik Not**")
    for lim in kb_meta.get("limitations", []):
        st.markdown(f"- {lim}")
