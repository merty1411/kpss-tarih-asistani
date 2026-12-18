"""
KPSS Tarih Asistanı - Favoriler Sayfası
(Kaydedilmiş Test Soruları ve Önemli Chatbot Açıklamaları)
"""

import streamlit as st

from backend.app_services import get_services, init_session_defaults
from backend.ui_theme import apply_modern_theme, render_brand_sidebar


st.set_page_config(
    page_title="Favoriler | KPSS Tarih Asistanı",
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
        <h1>Favoriler</h1>
        <p>Tekrar etmek üzere işaretlediğiniz KPSS Tarih soruları ve önemli asistan açıklamaları.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

filter_opt = st.radio(
    "Gösterim Filtresi",
    options=["Tümü", "Test Soruları", "Sohbet Notları"],
    horizontal=True,
)
type_map = {"Tümü": None, "Test Soruları": "question", "Sohbet Notları": "chat_note"}
items = db.list_favorites(item_type=type_map[filter_opt])

if not items:
    st.info(
        "Henüz favorilere eklenmiş bir soru veya sohbet notu yok. "
        "Test çözerken veya Chatbot yanıtlarında 'Favoriye Ekle' butonunu kullanabilirsiniz."
    )
else:
    for item in items:
        with st.container(border=True):
            c_left, c_right = st.columns([3.5, 1])
            with c_left:
                kind_lbl = "Test Sorusu" if item["item_type"] == "question" else "Sohbet Notu"
                st.caption(f"{kind_lbl} • {item.get('topic_name') or 'KPSS Tarih'} • {item['created_at']}")
                st.markdown(f"**{item['title']}**")
                st.markdown(item["content"])
            with c_right:
                if st.button("Kaldır", key=f"rem_fav_{item['ref_key']}", use_container_width=True):
                    db.remove_favorite(item["ref_key"])
                    st.rerun()
