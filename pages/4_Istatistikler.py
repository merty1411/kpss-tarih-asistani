"""
Öğrenci İstatistikleri, Hibrit RAG Karşılaştırması ve Akademik Model Değerlendirme Sayfası (Bölüm 7)
"""

import pandas as pd
import plotly.express as px
import streamlit as st

import config
from backend.app_services import (
    get_services,
    init_session_defaults,
    load_data_cleaning_and_coverage,
    load_model_report,
    load_qa_evaluation_report,
    load_rag_evaluation_report,
)
from backend.ui_theme import apply_modern_theme, render_brand_sidebar


st.set_page_config(
    page_title="Akademik İstatistik & Model | KPSS Tarih Asistanı",
    layout="wide",
    initial_sidebar_state="auto",
)
apply_modern_theme()

db, quiz_service, _ = get_services()
init_session_defaults(db)
stats = quiz_service.get_statistics()

with st.sidebar:
    render_brand_sidebar(stats=stats, db=db)

intent_report = load_model_report()
qa_report = load_qa_evaluation_report()
rag_report = load_rag_evaluation_report()
cleaning_report, coverage_report = load_data_cleaning_and_coverage()

st.markdown(
    """
    <div class="kpss-page-header">
        <h1>Akademik Değerlendirme ve Çalışma İstatistikleri</h1>
        <p>Öğrenci test performansı, veri seti kapsamı ve yerel derin öğrenme mimarilerinin karşılaştırmalı ölçüm sonuçları.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# 1. Öğrenci Test İstatistikleri
k1, k2, k3, k4 = st.columns(4)
k1.metric("Toplam Çözülen Soru", stats["total_answered"])
k2.metric("Doğru Sayısı", stats["correct_count"])
k3.metric("Yanlış Sayısı", stats["wrong_count"])
k4.metric("Başarı Yüzdesi", f"%{stats['accuracy_percent']}")

col_left, col_right = st.columns(2)
with col_left:
    st.subheader("Konu Bazında Test Performansı")
    topic_df = pd.DataFrame(stats["topic_breakdown"])
    if not topic_df.empty:
        fig_topic = px.bar(
            topic_df,
            x="accuracy",
            y="topic_name",
            orientation="h",
            text=topic_df.apply(lambda r: f"%{r['accuracy']} ({r['correct']}/{r['total']})", axis=1),
            labels={"accuracy": "Başarı (%)", "topic_name": "KPSS Tarih Konusu"},
            color="accuracy",
            color_continuous_scale=["#cbd5e1", "#0f2744"],
            range_x=[0, 112],
        )
        fig_topic.update_layout(
            height=340,
            margin=dict(l=10, r=20, t=15, b=15),
            coloraxis_showscale=False,
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_topic, use_container_width=True)

with col_right:
    st.subheader("Zaman İçerisindeki Gelişim")
    daily = stats["daily_progress"]
    if daily:
        daily_df = pd.DataFrame(daily)
        fig_time = px.line(
            daily_df,
            x="date",
            y="accuracy",
            markers=True,
            text="total",
            labels={"date": "Tarih", "accuracy": "Başarı (%)", "total": "Soru"},
            range_y=[0, 108],
        )
        fig_time.update_traces(line=dict(color="#0f2744", width=2.5), marker=dict(size=8, color="#1d4ed8"))
        fig_time.update_layout(height=340, margin=dict(l=10, r=20, t=15, b=15))
        st.plotly_chart(fig_time, use_container_width=True)
    else:
        st.info("Zaman serisi grafiği için Test Çöz sayfasından birkaç soru yanıtlayın.")

st.divider()

# 2. Üçlü Retrieval Karşılaştırması ve Çekimser Kalma Başarısı (Bölüm 7)
st.header("1. Bilgi Getirme (Retrieval) Mimarileri Karşılaştırması")
if rag_report:
    models = rag_report["models"]
    abs_m = rag_report["abstention_and_consistency"]
    h_rag = models["Hibrit RAG (BM25 + E5-Small FAISS + RRF)"]
    tf_m = models["TF-IDF + Cosine"]
    bg_m = models["PyTorch BiGRU Cross-Matcher"]

    st.caption(
        f"Aynı {rag_report['test_pool_size']} görülmemiş test sorusu üzerinde {rag_report['knowledge_chunks_total']:,} bilgi parçası arasında "
        f"ölçüm (veri sızıntısız GroupShuffleSplit)."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Hibrit RAG Recall@1 / P@1", f"%{h_rag['recall_at_1']*100:.2f}", f"TF-IDF: %{tf_m['recall_at_1']*100:.2f}")
    m2.metric("Hibrit RAG MRR@5", f"{h_rag['mrr_at_5']:.4f}", f"BiGRU: {bg_m['mrr_at_5']:.4f}")
    m3.metric("Çekimser Kalma Başarısı", f"%{abs_m['abstention_accuracy']*100:.1f}", f"{abs_m['ood_abstained']}/{abs_m['ood_total']} kapsam dışı ret")
    m4.metric("Yanlış Cevap Oranı", f"%{abs_m['false_answer_rate']*100:.1f}", f"İçi Tutarlılık: %{abs_m['in_domain_accuracy']*100:.1f}")

    comp_rows = [
        {
            "Mimari": name,
            "Precision@1 (%)": round(vals["precision_at_1"] * 100, 2),
            "Precision@3 (%)": round(vals["precision_at_3"] * 100, 2),
            "Precision@5 (%)": round(vals["precision_at_5"] * 100, 2),
            "Recall@1 (%)": round(vals["recall_at_1"] * 100, 2),
            "Recall@3 (%)": round(vals["recall_at_3"] * 100, 2),
            "Recall@5 (%)": round(vals["recall_at_5"] * 100, 2),
            "MRR@5": vals["mrr_at_5"],
        }
        for name, vals in models.items()
    ]
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    c_rag1, c_rag2 = st.columns(2)
    with c_rag1:
        p1 = config.REPORTS_DIR / "rag_architecture_comparison.png"
        if p1.exists():
            st.image(str(p1), caption="TF-IDF vs PyTorch BiGRU vs Hibrit Yerel RAG", use_container_width=True)
    with c_rag2:
        p2 = config.REPORTS_DIR / "abstention_evaluation.png"
        if p2.exists():
            st.image(str(p2), caption="Eşanlamlı Tutarlılık ve Çekimser Kalma Performansı", use_container_width=True)

st.divider()

# 3. PyTorch BiGRU Niyet Sınıflandırma Performansı
st.header("2. PyTorch BiGRU Niyet Sınıflandırma Modeli")
if intent_report and intent_report.get("metrics"):
    im = intent_report["metrics"]
    ic1, ic2, ic3, ic4 = st.columns(4)
    ic1.metric("Test Doğruluğu", f"%{im['test_accuracy']*100:.2f}")
    ic2.metric("Macro Precision", f"%{im['macro_precision']*100:.2f}")
    ic3.metric("Macro Recall", f"%{im['macro_recall']*100:.2f}")
    ic4.metric("Macro F1-Score", f"%{im['macro_f1']*100:.2f}")

    g1, g2, g3 = st.columns(3)
    with g1:
        if config.TRAINING_LOSS_PATH.exists():
            st.image(str(config.TRAINING_LOSS_PATH), caption="BiGRU Niyet Eğitim/Doğrulama Kaybı", use_container_width=True)
    with g2:
        if config.ACCURACY_GRAPH_PATH.exists():
            st.image(str(config.ACCURACY_GRAPH_PATH), caption="BiGRU Niyet Eğitim/Doğrulama Doğruluğu", use_container_width=True)
    with g3:
        if config.CONFUSION_MATRIX_PATH.exists():
            st.image(str(config.CONFUSION_MATRIX_PATH), caption="BiGRU Niyet Confusion Matrix", use_container_width=True)

    cls_rows = [
        {
            "Niyet Sınıfı": cls_name,
            "Precision (%)": round(vals["precision"] * 100, 1),
            "Recall (%)": round(vals["recall"] * 100, 1),
            "F1-Score (%)": round(vals["f1_score"] * 100, 1),
            "Örnek": vals["support"],
        }
        for cls_name, vals in intent_report["per_class_metrics"].items()
    ]
    st.dataframe(pd.DataFrame(cls_rows), use_container_width=True, hide_index=True)

st.divider()

# 4. Veri Seti Temizleme ve 14 KPSS Konusu Kapsamı
st.header("3. Entegre Türkçe Tarih Veri Setleri ve Kapsam")
if cleaning_report and coverage_report:
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Ham Kayıt Toplamı", f"{cleaning_report['total_raw_records']:,}")
    d2.metric("Temiz Dış Veri", f"{cleaning_report['total_external_cleaned']:,}")
    d3.metric("Müfredat Desteği", f"{cleaning_report['total_manual_supplement']:,}")
    d4.metric("Birleşik Kayıt", f"{cleaning_report['total_unified_records']:,}")

    src_rows = [
        {
            "Kaynak": name,
            "Lisans": info["license"],
            "Ham Kayıt": info["raw_loaded"],
            "Yinelenen Ayıklanan": info["duplicates_removed"],
            "Kapsam Dışı SQuAD": info["non_turkish_squad_filtered"],
            "Kullanılabilir Temiz": info["kept_after_cleaning"],
        }
        for name, info in cleaning_report["sources"].items()
    ]
    st.dataframe(pd.DataFrame(src_rows), use_container_width=True, hide_index=True)

    cov_df = pd.DataFrame(coverage_report["kpss_14_topics"]).rename(
        columns={
            "topic": "KPSS Konu Başlığı",
            "external_dataset_count": "Dış Veri Kaydı",
            "manual_kpss_count": "Müfredat Desteği",
            "total_count": "Toplam Kayıt",
            "external_coverage_status": "Kapsam Durumu",
        }
    )
    st.dataframe(cov_df, use_container_width=True, hide_index=True)
