"""Streamlit web UI for rag-exam-coach.

Run:  streamlit run app.py
All RAG/agent logic lives in the rag_exam_coach package; this file is UI only.
UI text is Turkish on purpose (Turkish study assistant).
"""
import re

import streamlit as st

st.set_page_config(page_title="Sınav Koçu", page_icon="📚", layout="centered")


@st.cache_resource(show_spinner="Sistem yükleniyor (notlar + ajanlar)...")
def load_backend():
    import rag_exam_coach as coach
    return coach


coach = load_backend()

st.title("📚 Ders Notlarından Sınav Koçu")
st.caption("Notlardan soru üretir, cevabını notlara göre puanlar. Çok ajanlı RAG · Gemini + ChromaDB")

st.session_state.setdefault("question", None)
st.session_state.setdefault("topic", "")
st.session_state.setdefault("evaluation", None)

with st.sidebar:
    st.header("⚙️ Ayarlar")
    show_sources = st.checkbox("Kullanılan notları göster", value=False)
    st.markdown("---")
    st.markdown(
        "**Örnek konular:**\n- word embeddings\n- attention mekanizması\n"
        "- n-gram dil modeli\n- encoder-decoder"
    )

topic = st.text_input(
    "Hangi konudan sınav olmak istersin?",
    placeholder="örn. word embeddings, attention, n-gram dil modeli",
)

if st.button("🎲 Soru Üret", type="primary", disabled=not topic.strip()):
    with st.spinner("Notlardan soru üretiliyor..."):
        st.session_state.question = coach.generate_question(topic.strip())
        st.session_state.topic = topic.strip()
        st.session_state.evaluation = None

if st.session_state.question:
    st.subheader("❓ Soru")
    st.info(st.session_state.question)

    answer = st.text_area("✍️ Cevabın", height=180, placeholder="Cevabını buraya yaz...")

    if st.button("✅ Değerlendir", disabled=not answer.strip()):
        with st.spinner("Cevabın notlara göre değerlendiriliyor..."):
            st.session_state.evaluation = coach.evaluate_answer(
                st.session_state.question, answer.strip()
            )

    if st.session_state.evaluation:
        st.subheader("📝 Değerlendirme")
        text = st.session_state.evaluation
        match = re.search(r"PUAN:\s*(\d+)", text)
        if match:
            score = int(match.group(1))
            st.metric("Puan", f"{score} / 100")
            st.progress(score / 100)
        st.markdown(text)

if show_sources and st.session_state.topic:
    st.divider()
    st.subheader("📄 Bu konuda notlardan getirilen parçalar")
    for source, page, content in coach.get_sources(st.session_state.topic):
        with st.expander(f"{source} — s.{page}"):
            st.write(content[:1200])
