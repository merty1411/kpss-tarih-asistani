"""
KPSS Tarih Asistanı - Canlı ve Dengeli Akademik Portal Teması.
Renk Paleti:
- Kenar Çubuğu: Derin Lacivert (#0F2744 -> #163761) + Altın/Açık Mavi vurgu
- Arka Plan: Ferah Buz Mavisi-Gri (#F3F6FB)
- Kartlar: Beyaz (#FFFFFF) + Konu/Metrik bazlı renkli üst şeritler (#1D4ED8, #0D9488, #D97706, #4F46E5)
"""

import uuid
from typing import Dict, Optional
import streamlit as st


def apply_modern_theme() -> None:
    """Tüm sayfalara renkli ama ciddi, yüksek kontrastlı ve mobil uyumlu arayüz stili uygular."""
    st.markdown(
        """
        <style>
        html, body, [class*="css"] {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            color: #0f172a;
        }

        [data-testid="stAppViewContainer"] {
            background-color: #f3f6fb;
            color: #0f172a;
        }

        [data-testid="stHeader"] {
            background: transparent !important;
            pointer-events: none;
        }
        [data-testid="stHeader"] button {
            pointer-events: auto;
            background: #ffffff !important;
            border: 1px solid #cbd5e1 !important;
            border-radius: 8px !important;
            color: #0f2744 !important;
        }

        [data-testid="stAppDeployButton"],
        [data-testid="stMainMenu"] {
            display: none !important;
        }

        .block-container {
            padding-top: 2.35rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1180px;
        }

        /* ---------------- Derin Lacivert Kenar Çubuğu ---------------- */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f2744 0%, #163761 100%) !important;
            border-right: 1px solid rgba(255, 255, 255, 0.1) !important;
        }
        [data-testid="stSidebarNav"] {
            display: none !important;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] strong {
            color: #ffffff !important;
        }
        [data-testid="stSidebar"] .stMarkdown p,
        [data-testid="stSidebar"] .stCaptionContainer p,
        [data-testid="stSidebar"] label p {
            color: #dbeafe !important;
        }

        /* Kenar çubuğu navigasyon linkleri */
        [data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {
            border-radius: 8px !important;
            padding: 0.48rem 0.75rem !important;
            margin-bottom: 0.22rem !important;
            border: 1px solid transparent !important;
            transition: background-color 0.15s ease !important;
        }
        [data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] p,
        [data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] span {
            color: #e2e8f0 !important;
            font-weight: 500 !important;
            font-size: 0.92rem !important;
        }
        [data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover {
            background-color: rgba(59, 130, 246, 0.22) !important;
        }
        [data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"] {
            background: linear-gradient(90deg, #2563eb 0%, #1d4ed8 100%) !important;
            border: 1px solid rgba(147, 197, 253, 0.4) !important;
        }
        [data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"] p,
        [data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"] span {
            color: #ffffff !important;
            font-weight: 700 !important;
        }

        /* Kenar çubuğu marka kutusu */
        .kpss-side-brand {
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(147, 197, 253, 0.25);
            border-left: 4px solid #f59e0b;
            border-radius: 10px;
            padding: 0.8rem 0.9rem;
            margin-bottom: 0.85rem;
        }
        .kpss-side-brand-title {
            color: #ffffff;
            font-weight: 800;
            font-size: 1.02rem;
            margin-bottom: 0.15rem;
        }
        .kpss-side-brand-sub {
            color: #bae6fd;
            font-size: 0.76rem;
            line-height: 1.32;
        }

        /* Kenar çubuğu içindeki seçici & metrik kontrastı */
        [data-testid="stSidebar"] div[data-baseweb="select"] > div {
            background-color: #ffffff !important;
            border: 1px solid #93c5fd !important;
            border-radius: 8px !important;
        }
        [data-testid="stSidebar"] div[data-baseweb="select"] * {
            color: #0f2744 !important;
        }
        [data-testid="stSidebar"] [data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.10) !important;
            border: 1px solid rgba(186, 230, 253, 0.24) !important;
            border-top: 3px solid #f59e0b !important;
            border-radius: 10px !important;
            min-height: auto !important;
            padding: 0.65rem 0.75rem !important;
        }
        [data-testid="stSidebar"] [data-testid="stMetricLabel"] p {
            color: #bae6fd !important;
            font-size: 0.78rem !important;
        }
        [data-testid="stSidebar"] [data-testid="stMetricValue"],
        [data-testid="stSidebar"] [data-testid="stMetricValue"] div {
            color: #ffffff !important;
            font-size: 1.35rem !important;
        }

        /* ---------------- Ana Sayfa Banner & Sayfa Başlıkları ---------------- */
        h1, h2, h3, h4 {
            color: #0f2744 !important;
            letter-spacing: -0.015em;
        }

        .kpss-hero-banner {
            background: linear-gradient(120deg, #0f2744 0%, #1d4ed8 100%);
            border-radius: 12px;
            padding: 1.45rem 1.7rem;
            margin-bottom: 1.15rem;
            border-bottom: 4px solid #f59e0b;
            box-shadow: 0 6px 18px rgba(15, 39, 68, 0.12);
        }
        .kpss-hero-pill {
            display: inline-block;
            background: rgba(245, 158, 11, 0.20);
            color: #fde68a;
            border: 1px solid rgba(251, 191, 36, 0.45);
            padding: 0.2rem 0.7rem;
            border-radius: 999px;
            font-size: 0.73rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            margin-bottom: 0.55rem;
        }
        .kpss-hero-banner h1 {
            color: #ffffff !important;
            font-size: 1.65rem !important;
            font-weight: 800 !important;
            margin: 0 0 0.35rem 0 !important;
        }
        .kpss-hero-banner p {
            color: #e0f2fe !important;
            font-size: 0.94rem;
            line-height: 1.55;
            margin: 0;
            max-width: 780px;
        }

        .kpss-page-header {
            background: #ffffff;
            border: 1px solid #dbe4f0;
            border-left: 5px solid #0f2744;
            border-top: 1px solid #dbe4f0;
            border-radius: 8px;
            padding: 0.72rem 1.15rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 1px 4px rgba(15, 39, 68, 0.04);
        }
        .kpss-page-header h1 {
            font-size: 1.28rem !important;
            font-weight: 700 !important;
            margin: 0 0 0.15rem 0 !important;
            padding: 0 !important;
            color: #0f2744 !important;
            line-height: 1.25 !important;
        }
        .kpss-page-header p {
            margin: 0 !important;
            color: #475569;
            font-size: 0.88rem;
            line-height: 1.4;
        }

        .kpss-question-stem {
            font-size: 1.12rem;
            font-weight: 600;
            color: #0f172a;
            line-height: 1.62;
            margin: 0.45rem 0 0.95rem 0;
            padding: 0.85rem 1rem;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-left: 4px solid #1d4ed8;
            border-radius: 8px;
        }

        .kpss-palette-legend {
            display: flex;
            gap: 0.75rem;
            flex-wrap: wrap;
            font-size: 0.78rem;
            color: #475569;
            margin: 0.4rem 0 0.65rem 0;
        }
        .kpss-dot {
            display: inline-block;
            width: 9px;
            height: 9px;
            border-radius: 50%;
            margin-right: 4px;
        }

        .kpss-card-titlebar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding-bottom: 0.55rem;
            margin-bottom: 0.65rem;
            border-bottom: 2px solid #e2e8f0;
        }
        .kpss-card-titlebar span.kpss-ctitle {
            font-size: 1.08rem;
            font-weight: 700;
            color: #0f2744;
        }
        .kpss-card-tag {
            font-size: 0.72rem;
            font-weight: 700;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            background: #eff6ff;
            color: #1d4ed8;
            border: 1px solid #bfdbfe;
        }
        .kpss-card-tag-teal {
            background: #f0fdfa;
            color: #0f766e;
            border-color: #99f6e4;
        }
        .kpss-card-tag-amber {
            background: #fffbeb;
            color: #b45309;
            border-color: #fde68a;
        }
        .kpss-mini-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.55rem;
            margin-top: 0.25rem;
        }
        .kpss-mini-tile {
            border-radius: 8px;
            padding: 0.65rem 0.8rem;
            border: 1px solid #e2e8f0;
        }
        .kpss-mini-tile .kpss-mt-lbl {
            font-size: 0.76rem;
            font-weight: 600;
            color: #475569;
            margin-bottom: 0.15rem;
        }
        .kpss-mini-tile .kpss-mt-val {
            font-size: 1.05rem;
            font-weight: 800;
            color: #0f2744;
        }

        /* Sınav sonuç ekranı kırmızı / yeşil / kehribar cevap buton-rozetleri */
        .kpss-ans-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin: 0.55rem 0 0.7rem 0;
        }
        .kpss-ans-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.42rem 0.85rem;
            border-radius: 8px;
            font-size: 0.88rem;
            font-weight: 700;
            line-height: 1.35;
        }
        .kpss-ans-wrong {
            background-color: #fee2e2;
            border: 1.5px solid #ef4444;
            color: #991b1b;
        }
        .kpss-ans-correct {
            background-color: #dcfce7;
            border: 1.5px solid #22c55e;
            color: #166534;
        }
        .kpss-ans-blank {
            background-color: #fef3c7;
            border: 1.5px solid #f59e0b;
            color: #92400e;
        }
        .kpss-status-tag {
            display: inline-block;
            padding: 0.14rem 0.55rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 700;
            margin-right: 0.4rem;
        }
        .kpss-exp-box {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-left: 3px solid #64748b;
            border-radius: 6px;
            padding: 0.55rem 0.8rem;
            font-size: 0.9rem;
            color: #1e293b;
            line-height: 1.5;
        }

        /* Renkli rozetler (Konu & Zorluk) */
        .kpss-badge-topic {
            display: inline-block;
            background: #dbeafe;
            color: #1e40af;
            border: 1px solid #bfdbfe;
            padding: 0.16rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            margin-right: 0.35rem;
        }
        .kpss-badge-easy {
            display: inline-block;
            background: #dcfce7;
            color: #166534;
            border: 1px solid #bbf7d0;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
        }
        .kpss-badge-med {
            display: inline-block;
            background: #fef3c7;
            color: #92400e;
            border: 1px solid #fde68a;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
        }
        .kpss-badge-hard {
            display: inline-block;
            background: #fee2e2;
            color: #991b1b;
            border: 1px solid #fecaca;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
        }

        /* Metrik kutuları: renk kodlu üst vurgular */
        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #dbe4f0;
            border-top: 4px solid #1d4ed8;
            border-radius: 10px;
            padding: 0.8rem 0.95rem;
            min-height: 94px;
            box-shadow: 0 2px 8px rgba(15, 39, 68, 0.04);
        }
        [data-testid="stHorizontalBlock"] > div:nth-child(2) [data-testid="stMetric"] {
            border-top-color: #0d9488;
        }
        [data-testid="stHorizontalBlock"] > div:nth-child(3) [data-testid="stMetric"] {
            border-top-color: #d97706;
        }
        [data-testid="stHorizontalBlock"] > div:nth-child(4) [data-testid="stMetric"] {
            border-top-color: #4f46e5;
        }
        [data-testid="stMetricLabel"] p {
            color: #475569 !important;
            font-weight: 600 !important;
            font-size: 0.82rem !important;
        }
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] div {
            color: #0f2744 !important;
            font-weight: 800 !important;
            font-size: clamp(1.25rem, 1.8vw, 1.7rem) !important;
            line-height: 1.2 !important;
            text-overflow: clip !important;
        }

        /* Çerçeveli içerik kartları */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #ffffff;
            border-radius: 10px !important;
            border: 1px solid #dbe4f0 !important;
            box-shadow: 0 3px 10px rgba(15, 39, 68, 0.04) !important;
        }

        /* Ana alan butonları (iç metin dahil kesilme/üç nokta önlenir) */
        .stButton > button {
            border-radius: 8px !important;
            font-weight: 600 !important;
            font-size: 0.85rem !important;
            border: 1px solid #cbd5e1 !important;
            background-color: #ffffff !important;
            color: #0f2744 !important;
            padding: 0.45rem 0.55rem !important;
            min-height: 42px !important;
            height: auto !important;
            white-space: normal !important;
            line-height: 1.28 !important;
            transition: all 0.15s ease !important;
        }
        .stButton > button div,
        .stButton > button p,
        .stButton > button span {
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
        }
        .stButton > button * {
            color: #0f2744 !important;
        }
        .stButton > button:hover {
            border-color: #2563eb !important;
            background-color: #eff6ff !important;
            color: #1d4ed8 !important;
        }
        .stButton > button:hover * {
            color: #1d4ed8 !important;
        }
        .stButton > button[kind="primary"],
        button[data-testid="stBaseButton-primary"] {
            background: linear-gradient(135deg, #1d4ed8 0%, #2563eb 100%) !important;
            border: none !important;
            color: #ffffff !important;
            box-shadow: 0 3px 10px rgba(37, 99, 235, 0.22) !important;
        }
        .stButton > button[kind="primary"] *,
        button[data-testid="stBaseButton-primary"] * {
            color: #ffffff !important;
        }
        .stButton > button[kind="primary"]:hover,
        button[data-testid="stBaseButton-primary"]:hover {
            background: linear-gradient(135deg, #1e40af 0%, #1d4ed8 100%) !important;
            color: #ffffff !important;
        }
        .stButton > button[kind="primary"]:hover *,
        button[data-testid="stBaseButton-primary"]:hover * {
            color: #ffffff !important;
        }

        /* Kenar çubuğu butonları (ana buton stillerinden sonra gelerek yüksek kontrast sağlar) */
        [data-testid="stSidebar"] .stButton > button,
        [data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
            background: rgba(255, 255, 255, 0.12) !important;
            border: 1px solid rgba(186, 230, 253, 0.35) !important;
            color: #ffffff !important;
            box-shadow: none !important;
        }
        [data-testid="stSidebar"] .stButton > button *,
        [data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] * {
            color: #ffffff !important;
        }
        [data-testid="stSidebar"] .stButton > button:hover,
        [data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
            background: rgba(56, 189, 248, 0.24) !important;
            border-color: #7dd3fc !important;
        }
        [data-testid="stSidebar"] .stButton > button[kind="primary"],
        [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
            background: #f59e0b !important;
            border: none !important;
            color: #0f172a !important;
            box-shadow: 0 3px 10px rgba(245, 158, 11, 0.30) !important;
        }
        [data-testid="stSidebar"] .stButton > button[kind="primary"] *,
        [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] * {
            color: #0f172a !important;
            font-weight: 700 !important;
        }
        [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover,
        [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover {
            background: #fbbf24 !important;
        }

        /* Sohbet mesajları: kullanıcı ve asistan net görsel ayrımı */
        [data-testid="stChatMessage"] {
            background-color: #ffffff !important;
            border: 1px solid #dbe4f0 !important;
            border-left: 4px solid #1d4ed8 !important;
            border-radius: 10px !important;
            padding: 0.8rem 1rem !important;
            margin-bottom: 0.6rem !important;
            box-shadow: 0 2px 6px rgba(15, 39, 68, 0.03) !important;
        }
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
            background-color: #eff6ff !important;
            border-color: #bfdbfe !important;
            border-left: 4px solid #0d9488 !important;
        }

        /* İlerleme çubuğu */
        [data-testid="stProgress"] > div > div {
            height: 8px !important;
            background-color: #e2e8f0 !important;
            border-radius: 999px !important;
        }
        [data-testid="stProgress"] > div > div > div > div {
            background-color: #1d4ed8 !important;
            border-radius: 999px !important;
        }

        /* Test şıkları (tüm sarmalayıcı katmanlar %100 tam genişlikte) */
        [data-testid="stRadio"],
        [data-testid="stRadio"] > div,
        [data-testid="stRadio"] div[role="radiogroup"],
        [data-testid="stRadio"] div[role="radiogroup"] > div {
            width: 100% !important;
            max-width: 100% !important;
        }
        [data-testid="stRadio"] div[role="radiogroup"] {
            gap: 0.5rem !important;
        }
        [data-testid="stRadio"] label[data-baseweb="radio"],
        div[role="radiogroup"] label {
            width: 100% !important;
            max-width: 100% !important;
            display: flex !important;
            align-items: center !important;
            background: #ffffff !important;
            border: 1.5px solid #cbd5e1 !important;
            border-radius: 8px !important;
            padding: 0.7rem 1rem !important;
            margin: 0 !important;
            cursor: pointer !important;
            transition: border-color 0.15s ease, background-color 0.15s ease !important;
            box-sizing: border-box !important;
        }
        [data-testid="stRadio"] label[data-baseweb="radio"] > div:last-child,
        div[role="radiogroup"] label > div:last-child {
            width: 100% !important;
        }
        [data-testid="stRadio"] label[data-baseweb="radio"]:hover,
        div[role="radiogroup"] label:hover {
            border-color: #2563eb !important;
            background: #eff6ff !important;
        }
        [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked),
        div[role="radiogroup"] label:has(input:checked) {
            border-color: #1d4ed8 !important;
            background: #eff6ff !important;
            box-shadow: inset 3px 0 0 #1d4ed8 !important;
        }
        [data-testid="stRadio"] label[data-baseweb="radio"] p,
        div[role="radiogroup"] label p {
            color: #0f172a !important;
            font-size: 0.96rem !important;
            font-weight: 500 !important;
            opacity: 1 !important;
            line-height: 1.45 !important;
        }
        [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p,
        div[role="radiogroup"] label:has(input:checked) p {
            color: #0f2744 !important;
            font-weight: 700 !important;
        }

        @media (max-width: 768px) {
            .block-container {
                padding-top: 2.2rem !important;
                padding-left: 0.75rem !important;
                padding-right: 0.75rem !important;
            }
            .kpss-hero-banner {
                padding: 1.1rem 1.05rem;
            }
            .kpss-hero-banner h1 {
                font-size: 1.32rem !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def difficulty_badge_html(diff: str) -> str:
    """Soru zorluğuna göre renkli rozet HTML'i döndürür."""
    d = (diff or "Orta").strip().lower()
    if d == "kolay":
        return '<span class="kpss-badge-easy">Kolay</span>'
    if d == "zor":
        return '<span class="kpss-badge-hard">Zor</span>'
    return '<span class="kpss-badge-med">Orta</span>'


def render_brand_sidebar(stats: Optional[Dict] = None, db=None) -> None:
    """Renkli, yüksek kontrastlı ve düzenli sol navigasyon menüsü."""
    st.markdown(
        """
        <div class="kpss-side-brand">
            <div class="kpss-side-brand-title">KPSS Tarih Asistanı</div>
            <div class="kpss-side-brand-sub">Yerel Doğal Dil İşleme ve Sınav Platformu</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    from streamlit.errors import StreamlitPageNotFoundError

    if st.button("+ Yeni Sohbet", type="primary", use_container_width=True, key="nav_new_chat"):
        # Eğer hâlihazırda mesajı olmayan boş bir oturum varsa yenisini yığmak yerine onu kullan
        reused_sid = None
        if db is not None:
            for s in db.list_chat_sessions():
                if s.get("message_count", 0) == 0 and not s.get("discussion_context_json"):
                    reused_sid = s["session_id"]
                    break
        if reused_sid:
            st.session_state.chat_session_id = reused_sid
        else:
            new_id = f"chat-{uuid.uuid4().hex[:8]}"
            if db is not None:
                db.ensure_chat_session(new_id, title="Yeni KPSS Sohbeti")
            st.session_state.chat_session_id = new_id
        try:
            st.switch_page("pages/1_Chatbot.py")
        except StreamlitPageNotFoundError:
            st.rerun()

    nav_items = [
        ("app.py", "Ana Sayfa", "🏠"),
        ("pages/1_Chatbot.py", "Sohbet Geçmişi", "💬"),
        ("pages/2_Testler.py", "Test Çöz", "📝"),
        ("pages/3_Konular.py", "Konu Anlatımları", "📚"),
        ("pages/5_Favoriler.py", "Favoriler", "⭐"),
        ("pages/6_Ayarlar.py", "Ayarlar", "⚙️"),
        ("pages/4_Istatistikler.py", "Akademik İstatistik & Model", "📊"),
    ]
    for page_path, label, icon in nav_items:
        try:
            st.page_link(page_path, label=label, icon=icon, use_container_width=True)
        except StreamlitPageNotFoundError:
            pass

    if stats is not None:
        st.divider()
        c1, c2 = st.columns(2)
        c1.metric("Çözülen", stats["total_answered"])
        c2.metric("Başarı", f"%{stats['accuracy_percent']}")
