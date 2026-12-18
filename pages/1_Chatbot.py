"""
KPSS Tarih Asistanı - Chatbot Sayfası
(Yerel BiGRU Niyet Sınıflandırıcı + Hibrit BM25/E5-Small FAISS RAG)
"""

import uuid
import streamlit as st

from backend.app_services import get_services, init_session_defaults
from backend.ui_theme import apply_modern_theme, render_brand_sidebar


st.set_page_config(
    page_title="Chatbot | KPSS Tarih Asistanı",
    layout="wide",
    initial_sidebar_state="auto",
)
apply_modern_theme()

db, quiz_service, chatbot_service = get_services()
init_session_defaults(db)

TOPIC_LABELS = {t["id"]: t["title"] for t in quiz_service.topics}


def _send_and_rerun(prompt_text: str) -> None:
    clean = (prompt_text or "").strip()
    if not clean:
        return
    try:
        chatbot_service.process_message(
            session_id=st.session_state.chat_session_id,
            message=clean,
        )
    except Exception as exc:
        st.error(f"Mesaj işlenirken hata oluştu: {exc}")
        return
    st.rerun()


with st.sidebar:
    render_brand_sidebar(db=db)
    st.divider()
    st.markdown("### Eski Sohbetler")

    sessions = db.list_chat_sessions()
    if not sessions:
        db.ensure_chat_session(st.session_state.chat_session_id, title="KPSS Çalışma Oturumu")
        sessions = db.list_chat_sessions()

    session_ids = [s["session_id"] for s in sessions]
    if st.session_state.chat_session_id not in session_ids:
        st.session_state.chat_session_id = session_ids[0]

    # Eski sohbetleri doğrudan kenar çubuğunda tıklanabilir liste olarak göster
    for s in sessions[:8]:
        is_active = s["session_id"] == st.session_state.chat_session_id
        short_t = s["title"][:26] + ("..." if len(s["title"]) > 26 else "")
        btn_text = f"{short_t} ({s['message_count']})"
        if st.button(
            btn_text,
            key=f"side_sess_{s['session_id']}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            if not is_active:
                st.session_state.chat_session_id = s["session_id"]
                st.rerun()

    if len(sessions) > 1:
        if st.button("Seçili Sohbeti Sil", key="side_del_sess", use_container_width=True):
            db.delete_chat_session(st.session_state.chat_session_id)
            remaining = db.list_chat_sessions()
            st.session_state.chat_session_id = remaining[0]["session_id"]
            st.rerun()

    current_session = db.ensure_chat_session(st.session_state.chat_session_id)
    active_topic_id = current_session.get("last_topic_id")
    st.divider()
    st.markdown("**Aktif Konu Bağlamı**")
    st.write(TOPIC_LABELS.get(active_topic_id, "Genel KPSS Tarih Çalışması"))
    st.caption(
        "Yanıtlar yerel BiGRU modeli ve doğrulanan tarih bilgi havuzu üzerinden üretilir; "
        "harici yapay zekâ API'si kullanılmaz."
    )

st.markdown(
    """
    <div class="kpss-page-header">
        <h1>KPSS Tarih Chatbot &amp; Sohbet Geçmişi</h1>
        <p>Konu anlatımı, neden-sonuç analizi, tarihsel karşılaştırma, kronoloji ve geçmiş sohbet oturumlarınız.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.session_state.pending_chat_prompt:
    pending = st.session_state.pending_chat_prompt
    st.session_state.pending_chat_prompt = None
    _send_and_rerun(pending)

current_session = db.ensure_chat_session(st.session_state.chat_session_id)
discussion_ctx = current_session.get("discussion_context")
messages = db.get_chat_messages(st.session_state.chat_session_id)

# Ana ekranda da eski sohbetleri önizlemeyle görebilme paneli
past_non_empty = [s for s in sessions if s["message_count"] > 0]
with st.expander(f"Kayıtlı Eski Sohbetler ({len(sessions)} Oturum)", expanded=(not messages and len(past_non_empty) > 0)):
    for s in sessions:
        is_cur = s["session_id"] == st.session_state.chat_session_id
        with st.container(border=True):
            sc1, sc2, sc3 = st.columns([3.3, 0.85, 0.75])
            with sc1:
                badge = "<span class='kpss-badge-topic'>Aktif</span>" if is_cur else ""
                t_lbl = TOPIC_LABELS.get(s.get("last_topic_id"), "Genel KPSS Tarih")
                st.markdown(
                    f"{badge}<strong>{s['title']}</strong> "
                    f"<span style='color:#64748b;font-size:0.82rem;'>• {t_lbl} • {s['message_count']} mesaj • {s['updated_at']}</span>",
                    unsafe_allow_html=True,
                )
                preview = (s.get("last_message") or "").replace("\n", " ").strip()
                if preview:
                    st.caption(preview[:130] + ("..." if len(preview) > 130 else ""))
                else:
                    st.caption("Henüz mesaj gönderilmemiş yeni oturum.")
            with sc2:
                if st.button(
                    "Açık" if is_cur else "Aç",
                    key=f"hist_open_{s['session_id']}",
                    type="primary" if is_cur else "secondary",
                    disabled=is_cur,
                    use_container_width=True,
                ):
                    st.session_state.chat_session_id = s["session_id"]
                    st.rerun()
            with sc3:
                if st.button(
                    "Sil",
                    key=f"hist_del_{s['session_id']}",
                    disabled=(len(sessions) <= 1),
                    use_container_width=True,
                ):
                    db.delete_chat_session(s["session_id"])
                    if is_cur:
                        rem = db.list_chat_sessions()
                        st.session_state.chat_session_id = rem[0]["session_id"]
                    st.rerun()

if discussion_ctx:
    with st.container(border=True):
        dc_col1, dc_col2 = st.columns([3.3, 1])
        with dc_col1:
            st.markdown(
                f"**Soru #{discussion_ctx['question_id']} Tartışma Bağlamı — {discussion_ctx['topic_name']}**"
            )
            st.write(discussion_ctx["question"])
            st.caption(
                f"Seçiminiz: {discussion_ctx['selected_answer']}) {discussion_ctx['selected_option_text']} | "
                f"Doğru Cevap: {discussion_ctx['correct_answer']}) {discussion_ctx['correct_option_text']}"
            )
        with dc_col2:
            if st.button("Genel Sohbete Dön", use_container_width=True):
                db.update_session_context(session_id=st.session_state.chat_session_id, discussion_context=None)
                st.rerun()

messages = db.get_chat_messages(st.session_state.chat_session_id)
active_q_id = current_session.get("active_question_id")

if not messages:
    with st.chat_message("assistant"):
        st.markdown(
            "Merhaba. KPSS Tarih konularında çalışma yapabilir, iki tarihî olayı karşılaştırabilir, "
            "kronoloji sorabilir veya test sorusu çözebilirsiniz."
        )
        st.caption("Konu: Genel KPSS Tarih | Kaynak: KPSS Eğitim Asistanı")

    with st.container(border=True):
        st.markdown("**Başlangıç Seçenekleri**")
        starter_modes = [
            ("Konu Anlatımı", "Osmanlı Kuruluş Dönemi'ni anlatır mısın?"),
            ("Soru Çözümü", "Bana KPSS Tarih sorusu sor"),
            ("Tarihî Olayları Karşılaştırma", "Tanzimat ve Islahat Fermanı arasındaki farklar nelerdir?"),
            ("Konu Tekrarı (Kronoloji)", "Kurtuluş Savaşı kronolojisi nedir?"),
        ]
        m_cols = st.columns(4)
        for idx, (btn_lbl, prompt_val) in enumerate(starter_modes):
            with m_cols[idx]:
                if st.button(btn_lbl, key=f"starter_mode_{idx}", use_container_width=True):
                    _send_and_rerun(prompt_val)

for msg_idx, msg in enumerate(messages):
    role = "user" if msg["role"] == "user" else "assistant"
    meta = msg.get("metadata") or {}

    with st.chat_message(role):
        st.markdown(msg["content"])

        if role == "assistant":
            topic_txt = meta.get("topic") or "KPSS Tarih"
            source_txt = meta.get("source") or "KPSS Eğitim Asistanı"
            conf = msg.get("confidence")
            conf_str = f"%{conf * 100:.1f}" if conf is not None else "-"

            foot_l, foot_r = st.columns([4, 1])
            with foot_l:
                st.caption(f"Konu: {topic_txt} | Kaynak: {source_txt} | Güven: {conf_str}")
            with foot_r:
                fav_key = f"chat_msg_{msg['id']}"
                is_fav = db.is_favorite(fav_key)
                fav_label = "Favoride" if is_fav else "Favoriye Ekle"
                if st.button(fav_label, key=f"fav_btn_{msg['id']}", use_container_width=True):
                    if is_fav:
                        db.remove_favorite(fav_key)
                    else:
                        db.add_favorite(
                            item_type="chat_note",
                            ref_key=fav_key,
                            title=f"{topic_txt} ({source_txt})",
                            content=msg["content"],
                            topic_name=topic_txt,
                        )
                    st.rerun()

            ctx_txt = meta.get("context")
            if ctx_txt and ctx_txt not in msg["content"]:
                with st.expander("Kaynak Bağlam Metni"):
                    st.write(ctx_txt)

            q_card = meta.get("question_card")
            if q_card and active_q_id and int(q_card["id"]) == int(active_q_id):
                st.markdown("**Hızlı Cevap Seçimi**")
                btn_cols = st.columns(6)
                for idx, letter in enumerate(["A", "B", "C", "D", "E"]):
                    with btn_cols[idx]:
                        if st.button(letter, key=f"mcq_{msg['id']}_{letter}", use_container_width=True):
                            _send_and_rerun(letter)
                with btn_cols[5]:
                    if st.button("İpucu", key=f"mcq_{msg['id']}_hint", use_container_width=True):
                        _send_and_rerun("İpucu verir misin?")

            related_qs = meta.get("related_questions") or []
            if related_qs and msg_idx == len(messages) - 1:
                st.caption("İlgili Sorular ve Devam Önerileri:")
                rel_cols = st.columns(len(related_qs))
                for r_idx, rq in enumerate(related_qs):
                    with rel_cols[r_idx]:
                        if st.button(rq, key=f"rel_{msg['id']}_{r_idx}", use_container_width=True):
                            _send_and_rerun(rq)

user_input = st.chat_input("KPSS Tarih sorunuzu yazın (Enter ile gönder, Shift+Enter ile yeni satır)...")
if user_input:
    _send_and_rerun(user_input)
