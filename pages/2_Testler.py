"""
KPSS Tarih Sınav Modülü (Bölüm 5)
- Konu Bazlı Testler, Genel KPSS Tarih Denemesi ve Yanlışları Tekrar Çözme
- Sınav Modu (Önceki/Sonraki gezinme, cevapların korunması, Boş/Doğru/Yanlış sonucu)
- Yanlış cevaplarda tam soru bağlamıyla doğrudan Chatbot'a geçiş ("Chat'e Sor")
"""

import random
import uuid
from typing import Dict, List
import streamlit as st

from backend.app_services import get_services, init_session_defaults
from backend.ui_theme import apply_modern_theme, difficulty_badge_html, render_brand_sidebar


st.set_page_config(
    page_title="Test Çöz | KPSS Tarih Asistanı",
    layout="wide",
    initial_sidebar_state="auto",
)
apply_modern_theme()

db, quiz_service, chatbot_service = get_services()
init_session_defaults(db)
stats = quiz_service.get_statistics()

with st.sidebar:
    render_brand_sidebar(stats=stats, db=db)

# Sınav oturumu state başlangıçları
if "exam_type" not in st.session_state:
    st.session_state.exam_type = "Konu Bazlı Test"
if "exam_mode" not in st.session_state:
    saved_mode = db.get_setting("default_test_mode", "Sınav Modu (Sonunda Değerlendir)")
    if saved_mode.startswith("Sınav Modu"):
        saved_mode = "Sınav Modu (Sonunda Değerlendir)"
    st.session_state.exam_mode = saved_mode
if "exam_q_ids" not in st.session_state:
    st.session_state.exam_q_ids = []
if "exam_idx" not in st.session_state:
    st.session_state.exam_idx = 0
if "exam_answers" not in st.session_state:
    st.session_state.exam_answers = {}  # {qid: "A".."E"}
if "exam_submitted" not in st.session_state:
    st.session_state.exam_submitted = False
if "exam_results" not in st.session_state:
    st.session_state.exam_results = None
if "exam_filter_sig" not in st.session_state:
    st.session_state.exam_filter_sig = None
if "practice_feedback" not in st.session_state:
    st.session_state.practice_feedback = None
if "practice_show_hint" not in st.session_state:
    st.session_state.practice_show_hint = False

topics = quiz_service.get_topics()
topic_options = {"all": "Tüm KPSS Tarih Konuları"}
for t in topics:
    topic_options[t["id"]] = f"{t['title']} ({t['question_count']} Soru)"


def _build_question_pool(exam_type: str, topic_filter: str) -> List[Dict]:
    if exam_type == "Yanlış Yaptıklarım":
        return quiz_service.get_questions(topic_id=topic_filter, wrong_only=True)
    if exam_type == "Genel KPSS Denemesi":
        all_qs = quiz_service.get_questions(topic_id="all", wrong_only=False)
        try:
            deneme_len = int(db.get_setting("deneme_soru_sayisi", "20"))
        except ValueError:
            deneme_len = 20
        rng = random.Random(42 + stats["total_answered"])
        sampled = list(all_qs)
        rng.shuffle(sampled)
        return sampled[: min(deneme_len, len(sampled))]
    return quiz_service.get_questions(topic_id=topic_filter, wrong_only=False)


def _reset_exam_state(new_pool: List[Dict], sig: str) -> None:
    st.session_state.exam_q_ids = [int(q["id"]) for q in new_pool]
    st.session_state.exam_idx = 0
    st.session_state.nav_block_idx = 0
    st.session_state.exam_answers = {}
    st.session_state.exam_submitted = False
    st.session_state.exam_results = None
    st.session_state.exam_filter_sig = sig
    st.session_state.practice_feedback = None
    st.session_state.practice_show_hint = False


def _launch_chat_for_question(question_id: int, selected_answer: str) -> None:
    """Yanlış yapılan sorunun tüm bağlamıyla doğrudan Chatbot ekranına geçer."""
    disc_sid = f"quiz-discuss-q{question_id}-{uuid.uuid4().hex[:6]}"
    chatbot_service.start_question_discussion(
        session_id=disc_sid,
        question_id=int(question_id),
        selected_answer=selected_answer,
    )
    st.session_state.chat_session_id = disc_sid
    st.switch_page("pages/1_Chatbot.py")


st.markdown(
    """
    <div class="kpss-page-header">
        <h1>KPSS Tarih Sınav Modülü</h1>
        <p>Konu bazlı testler ve genel denemeler; yanlış cevaplarda doğrudan 'Chat'e Sor' ile soruya özel analiz.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Üst Sınav Yapılandırma Çubuğu
with st.container(border=True):
    c_type, c_topic, c_mode = st.columns([1.2, 1.45, 1.35])
    with c_type:
        wrong_cnt = len(db.get_unresolved_wrong_question_ids())
        exam_types = ["Konu Bazlı Test", "Genel KPSS Denemesi", "Yanlış Yaptıklarım"]
        cur_type_idx = exam_types.index(st.session_state.exam_type) if st.session_state.exam_type in exam_types else 0
        selected_exam_type = st.selectbox(
            "Test Türü",
            options=exam_types,
            index=cur_type_idx,
            format_func=lambda x: f"{x} ({wrong_cnt})" if x == "Yanlış Yaptıklarım" else x,
        )
        st.session_state.exam_type = selected_exam_type

    with c_topic:
        topic_keys = list(topic_options.keys())
        default_t_idx = (
            topic_keys.index(st.session_state.quiz_topic_filter)
            if st.session_state.quiz_topic_filter in topic_keys
            else 0
        )
        selected_topic = st.selectbox(
            "Konu Seçimi",
            options=topic_keys,
            index=default_t_idx,
            disabled=(selected_exam_type == "Genel KPSS Denemesi"),
            format_func=lambda k: topic_options[k],
        )
        st.session_state.quiz_topic_filter = selected_topic

    with c_mode:
        mode_opts = ["Sınav Modu (Sonunda Değerlendir)", "Çalışma Modu (Anında Kontrol)"]
        m_idx = mode_opts.index(st.session_state.exam_mode) if st.session_state.exam_mode in mode_opts else 0
        selected_mode = st.selectbox("Değerlendirme Şekli", options=mode_opts, index=m_idx)
        if selected_mode != st.session_state.exam_mode:
            st.session_state.exam_mode = selected_mode
            st.session_state.exam_submitted = False
            st.session_state.exam_results = None
            st.session_state.practice_feedback = None

cur_sig = f"{selected_exam_type}:{selected_topic if selected_exam_type != 'Genel KPSS Denemesi' else 'all'}"
if st.session_state.exam_filter_sig != cur_sig:
    pool = _build_question_pool(selected_exam_type, selected_topic)
    _reset_exam_state(pool, cur_sig)

# Geçerli soru listesini ID sırasına göre kur
question_lookup = {int(q["id"]): q for q in quiz_service.get_questions(topic_id="all", include_answers=False)}
questions = [question_lookup[qid] for qid in st.session_state.exam_q_ids if qid in question_lookup]

if not questions:
    st.info(
        "Tekrar çözmeniz gereken yanlış yapılmış soru kalmadı."
        if selected_exam_type == "Yanlış Yaptıklarım"
        else "Seçili filtre için soru bulunamadı."
    )
    if selected_exam_type == "Yanlış Yaptıklarım":
        if st.button("Konu Bazlı Testlere Dön", type="primary"):
            st.session_state.exam_type = "Konu Bazlı Test"
            st.session_state.exam_filter_sig = None
            st.rerun()
    st.stop()

is_exam_mode = st.session_state.exam_mode.startswith("Sınav Modu")

# ---------------- SINAV SONUÇ EKRANI ----------------
if is_exam_mode and st.session_state.exam_submitted and st.session_state.exam_results is not None:
    res = st.session_state.exam_results
    st.markdown("### Sınav Sonuç Raporu")

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Doğru", res["correct"])
    r2.metric("Yanlış", res["wrong"])
    r3.metric("Boş", res["blank"])
    r4.metric("Başarı Yüzdesi", f"%{res['accuracy']}")

    top_act1, top_act2 = st.columns([1.2, 3])
    with top_act1:
        if st.button("Yeni Test Başlat", type="primary", use_container_width=True):
            pool = _build_question_pool(selected_exam_type, selected_topic)
            _reset_exam_state(pool, cur_sig)
            st.rerun()

    wrong_items = [item for item in res["items"] if not item["is_correct"]]
    if wrong_items:
        st.markdown("### Yanlış ve Boş Soruların İncelenmesi")
        for item in wrong_items:
            with st.container(border=True):
                is_blank = item["selected_answer"] is None
                status_cls = "kpss-ans-blank" if is_blank else "kpss-ans-wrong"
                status_lbl = "Boş Bırakıldı" if is_blank else "Yanlış Cevap"

                st.markdown(
                    f"<div style='margin-bottom:0.35rem;'>"
                    f"<span class='kpss-status-tag {status_cls}'>{status_lbl}</span>"
                    f"<span class='kpss-badge-topic'>{item['topic_name']}</span>"
                    f"<span style='color:#64748b;font-size:0.82rem;font-weight:600;'>Soru #{item['question_id']}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(f"**{item['question']}**")

                c_info, c_btn = st.columns([3.3, 1.05])
                with c_info:
                    sel_txt = (
                        f"✕ Seçtiğiniz: {item['selected_answer']}) {item['options'][item['selected_answer']]}"
                        if item["selected_answer"]
                        else "— Seçtiğiniz: Boş Bırakıldı"
                    )
                    sel_pill_cls = "kpss-ans-blank" if is_blank else "kpss-ans-wrong"
                    cor_txt = f"✓ Doğru Cevap: {item['correct_answer']}) {item['options'][item['correct_answer']]}"

                    st.markdown(
                        f"<div class='kpss-ans-row'>"
                        f"<span class='kpss-ans-pill {sel_pill_cls}'>{sel_txt}</span>"
                        f"<span class='kpss-ans-pill kpss-ans-correct'>{cor_txt}</span>"
                        f"</div>"
                        f"<div class='kpss-exp-box'><strong>Kısa Açıklama:</strong> {item['explanation']}</div>",
                        unsafe_allow_html=True,
                    )
                with c_btn:
                    st.write("")
                    if st.button(
                        "Chat'e Sor",
                        key=f"ask_chat_res_{item['question_id']}",
                        type="primary",
                        use_container_width=True,
                    ):
                        # Boş bırakıldıysa tartışma için A dışı bir çeldirici veya seçilen şıkkı gönder
                        fallback_sel = item["selected_answer"] or next(
                            k for k in ["A", "B", "C", "D", "E"] if k != item["correct_answer"]
                        )
                        _launch_chat_for_question(item["question_id"], fallback_sel)
    else:
        st.success("Tebrikler, tüm soruları doğru yanıtladınız.")

    with st.expander("Tüm Soruların Cevap Anahtarı"):
        for item in res["items"]:
            if item["is_correct"]:
                tag_cls, durum = "kpss-ans-correct", "✓ Doğru"
            elif not item["selected_answer"]:
                tag_cls, durum = "kpss-ans-blank", "— Boş"
            else:
                tag_cls, durum = "kpss-ans-wrong", "✕ Yanlış"
            st.markdown(
                f"<div style='padding:0.35rem 0;border-bottom:1px solid #f1f5f9;'>"
                f"<span class='kpss-status-tag {tag_cls}'>{durum}</span>"
                f"<strong>Soru #{item['question_id']}</strong> "
                f"<span style='color:#475569;font-size:0.85rem;'>(Seçim: <strong>{item['selected_answer'] or '-'}</strong> | Doğru: <strong>{item['correct_answer']}</strong>)</span> — "
                f"{item['question']}"
                f"</div>",
                unsafe_allow_html=True,
            )
    st.stop()

# ---------------- AKTİF SORU EKRANI ----------------
if st.session_state.exam_idx >= len(questions):
    st.session_state.exam_idx = 0

q = questions[st.session_state.exam_idx]
qid = int(q["id"])
total_q = len(questions)
answered_count = sum(1 for item_q in questions if int(item_q["id"]) in st.session_state.exam_answers)


def _submit_full_exam() -> None:
    correct_cnt = 0
    wrong_cnt_res = 0
    blank_cnt = 0
    items_report = []
    for item_q in questions:
        iqid = int(item_q["id"])
        full_item = quiz_service.get_question(iqid)
        sel_ans = st.session_state.exam_answers.get(iqid)
        cor_ans = full_item["correct_answer"]
        if sel_ans is None:
            blank_cnt += 1
            items_report.append({
                "question_id": iqid,
                "topic_name": full_item["topic_name"],
                "question": full_item["question"],
                "options": full_item["options"],
                "selected_answer": None,
                "correct_answer": cor_ans,
                "is_correct": False,
                "explanation": full_item["explanation"],
            })
        else:
            sub = quiz_service.submit_answer(iqid, sel_ans, session_id="exam-mode")
            if sub["is_correct"]:
                correct_cnt += 1
            else:
                wrong_cnt_res += 1
            items_report.append({
                "question_id": iqid,
                "topic_name": full_item["topic_name"],
                "question": full_item["question"],
                "options": full_item["options"],
                "selected_answer": sel_ans,
                "correct_answer": cor_ans,
                "is_correct": sub["is_correct"],
                "explanation": sub["explanation"],
            })
    answered_tot = correct_cnt + wrong_cnt_res
    acc = round((correct_cnt / total_q) * 100, 1) if total_q else 0.0
    st.session_state.exam_results = {
        "correct": correct_cnt,
        "wrong": wrong_cnt_res,
        "blank": blank_cnt,
        "answered": answered_tot,
        "accuracy": acc,
        "items": items_report,
    }
    st.session_state.exam_submitted = True
    st.rerun()


def _render_question_paper() -> None:
    with st.container(border=True):
        head_l, head_r = st.columns([3.5, 1.0])
        with head_l:
            diff_badge = difficulty_badge_html(q["difficulty"])
            st.markdown(
                f"<div style='display:flex;align-items:center;flex-wrap:wrap;gap:6px;'>"
                f"<span class='kpss-badge-topic'>{q['topic_name']}</span>"
                f"{diff_badge}"
                f"<span style='color:#475569;font-size:0.84rem;font-weight:600;margin-left:4px;'>"
                f"Soru {st.session_state.exam_idx + 1} / {total_q}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with head_r:
            fav_key = f"quiz_q_{qid}"
            q_is_fav = db.is_favorite(fav_key)
            if st.button("Favoriden Çıkar" if q_is_fav else "Favoriye Ekle", key=f"fav_q_{qid}", use_container_width=True):
                if q_is_fav:
                    db.remove_favorite(fav_key)
                else:
                    full_q = quiz_service.get_question(qid)
                    cor_k = full_q["correct_answer"]
                    content_str = (
                        f"{full_q['question']}\n\n"
                        f"**Doğru Cevap:** {cor_k}) {full_q['options'][cor_k]}\n\n"
                        f"**Açıklama:** {full_q['explanation']}"
                    )
                    db.add_favorite(
                        item_type="question",
                        ref_key=fav_key,
                        title=f"Soru #{qid} — {q['topic_name']}",
                        content=content_str,
                        topic_name=q["topic_name"],
                    )
                st.rerun()

        st.markdown(f"<div class='kpss-question-stem'>{q['question']}</div>", unsafe_allow_html=True)

        option_keys = list(q["options"].keys())
        saved_choice = st.session_state.exam_answers.get(qid)
        radio_idx = option_keys.index(saved_choice) if saved_choice in option_keys else None

        practice_locked = (
            not is_exam_mode
            and st.session_state.practice_feedback is not None
            and int(st.session_state.practice_feedback["question_id"]) == qid
        )

        radio_key = f"exam_radio_{qid}_{st.session_state.exam_idx}"
        selected_choice = st.radio(
            "Seçenekler",
            options=option_keys,
            index=radio_idx,
            format_func=lambda k: f"{k})  {q['options'][k]}",
            key=radio_key,
            disabled=practice_locked,
            label_visibility="collapsed",
        )

        if selected_choice is not None:
            st.session_state.exam_answers[qid] = selected_choice

        st.write("")
        if is_exam_mode:
            nav1, nav2, nav3 = st.columns([1, 1, 1])
            with nav1:
                if st.button("← Önceki Soru", disabled=(st.session_state.exam_idx == 0), use_container_width=True):
                    st.session_state.exam_idx -= 1
                    st.session_state.nav_block_idx = st.session_state.exam_idx // 20
                    st.rerun()
            with nav2:
                if st.button("Boş Bırak", disabled=(qid not in st.session_state.exam_answers), use_container_width=True):
                    st.session_state.exam_answers.pop(qid, None)
                    st.session_state.pop(radio_key, None)
                    st.rerun()
            with nav3:
                if st.button("Sonraki Soru →", disabled=(st.session_state.exam_idx >= total_q - 1), use_container_width=True):
                    st.session_state.exam_idx += 1
                    st.session_state.nav_block_idx = st.session_state.exam_idx // 20
                    st.rerun()
        else:
            p1, p2, p3 = st.columns([1, 1, 1.3])
            with p1:
                if st.button("← Önceki", disabled=(st.session_state.exam_idx == 0), use_container_width=True):
                    st.session_state.exam_idx -= 1
                    st.session_state.practice_feedback = None
                    st.session_state.practice_show_hint = False
                    st.rerun()
            with p2:
                if st.button("İpucu", use_container_width=True):
                    st.session_state.practice_show_hint = not st.session_state.practice_show_hint
            with p3:
                if not practice_locked:
                    if st.button("Cevabı Kontrol Et", type="primary", disabled=(selected_choice is None), use_container_width=True):
                        res_one = quiz_service.submit_answer(qid, selected_choice, session_id="practice-mode")
                        st.session_state.practice_feedback = res_one
                        st.rerun()
                else:
                    next_lbl = "Sonraki Soru →" if st.session_state.exam_idx < total_q - 1 else "Başa Dön"
                    if st.button(next_lbl, type="primary", use_container_width=True):
                        st.session_state.exam_idx = st.session_state.exam_idx + 1 if st.session_state.exam_idx < total_q - 1 else 0
                        st.session_state.practice_feedback = None
                        st.session_state.practice_show_hint = False
                        st.rerun()

            if st.session_state.practice_show_hint:
                st.warning(f"İpucu: {q['hint']}")

            if practice_locked:
                fb = st.session_state.practice_feedback
                if fb["is_correct"]:
                    st.success(f"Doğru Cevap: {fb['correct_answer']}) {fb['correct_option_text']}\n\n{fb['explanation']}")
                else:
                    st.error(
                        f"Yanlış Cevap. Seçiminiz: {fb['selected_answer']} | "
                        f"Doğru Cevap: {fb['correct_answer']}) {fb['correct_option_text']}\n\n"
                        f"Açıklama: {fb['explanation']}"
                    )
                    if st.button("Chat'e Sor", type="primary", key=f"practice_ask_chat_{qid}"):
                        _launch_chat_for_question(qid, fb["selected_answer"])


def _render_exam_navigator() -> None:
    with st.container(border=True):
        st.markdown("**Soru Gezgini**")
        st.progress(answered_count / total_q, text=f"İşaretlenen: {answered_count} / {total_q} • Boş: {total_q - answered_count}")
        st.markdown(
            "<div class='kpss-palette-legend'>"
            "<span><span class='kpss-dot' style='background:#1d4ed8;'></span>Aktif</span>"
            "<span><span class='kpss-dot' style='background:#0d9488;'></span>İşaretli (✓)</span>"
            "<span><span class='kpss-dot' style='background:#cbd5e1;'></span>Boş</span>"
            "</div>",
            unsafe_allow_html=True,
        )

        # Sayfalama (her blokta en fazla 20 soru numarası, temiz seçici + 4'lü ızgara)
        block_size = 20
        if "nav_block_idx" not in st.session_state:
            st.session_state.nav_block_idx = st.session_state.exam_idx // block_size
        total_blocks = (total_q + block_size - 1) // block_size
        if st.session_state.nav_block_idx >= total_blocks:
            st.session_state.nav_block_idx = 0
        if total_blocks > 1:
            block_opts = list(range(total_blocks))
            chosen_b = st.selectbox(
                "Soru Grubu",
                options=block_opts,
                index=st.session_state.nav_block_idx,
                format_func=lambda b: f"Soru {b * block_size + 1} – {min((b + 1) * block_size, total_q)}",
                key="nav_block_select",
                label_visibility="collapsed",
            )
            st.session_state.nav_block_idx = chosen_b
            start_i = chosen_b * block_size
        else:
            start_i = 0
        end_i = min(start_i + block_size, total_q)

        cols_per_row = 4
        for row_start in range(start_i, end_i, cols_per_row):
            row_cols = st.columns(cols_per_row)
            for offset in range(cols_per_row):
                idx = row_start + offset
                if idx >= end_i:
                    break
                iq = int(questions[idx]["id"])
                is_cur = idx == st.session_state.exam_idx
                is_ans = iq in st.session_state.exam_answers
                btn_lbl = f"{idx + 1}✓" if (is_ans and not is_cur) else f"{idx + 1}"
                with row_cols[offset]:
                    if st.button(
                        btn_lbl,
                        key=f"pal_{idx}",
                        type="primary" if is_cur else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state.exam_idx = idx
                        st.rerun()

        st.divider()
        if st.button("Testi Bitir ve Değerlendir", type="primary", use_container_width=True):
            _submit_full_exam()


if is_exam_mode:
    col_q, col_nav = st.columns([2.25, 1.2], gap="medium")
    with col_q:
        _render_question_paper()
    with col_nav:
        _render_exam_navigator()
else:
    st.progress((st.session_state.exam_idx + 1) / total_q, text=f"Soru {st.session_state.exam_idx + 1} / {total_q}")
    _render_question_paper()
