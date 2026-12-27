import sqlite3, sys
from pathlib import Path
import pandas as pd
import streamlit as st
sys.path.insert(0, str(Path(__file__).parent / "src"))
from clinrag.evaluate import evaluate
from clinrag.pipeline import Copilot

st.set_page_config(page_title="Clinical RAG Copilot", page_icon="🏥", layout="wide")
bot = st.cache_resource(Copilot)()
st.title("🏥 Clinical RAG Copilot")
st.caption("Demo on fictional hospital policies. Not for real clinical decisions.")
role = st.sidebar.selectbox("Role (demo)", ["nurse", "doctor", "admin"])
mode = st.sidebar.radio("Retrieval mode", ["hybrid", "bm25", "dense"])
ask, ev, mon, kb = st.tabs(["Ask", "Evaluation", "Monitoring", "Knowledge base"])
with ask:
    question = st.text_input("Question", "How fast must a doctor review suspected sepsis?")
    if st.button("Ask", type="primary"):
        r = bot.ask(question, role, mode)
        a, b, c = st.columns(3)
        a.metric("Status", r["status"]); b.metric("Latency (ms)", r["latency_ms"]); c.metric("Sources", len(r["sources"]))
        st.info(r["answer"])
        for s in r["sources"]:
            with st.expander(f"[{s['n']}] {s['title']} / {s['section']} (score {s['score']})"):
                st.write(s["text"])
with ev:
    if st.button("Run evaluation"):
        results = [evaluate(bot, m) for m in ("bm25", "dense", "hybrid")]
        table = pd.DataFrame([r[0] for r in results]).set_index("mode")
        st.dataframe(table); st.bar_chart(table, stack=False)
        st.subheader("Hybrid test cases"); st.dataframe(pd.DataFrame(results[2][1]))
with mon:
    with sqlite3.connect(bot.db_path) as db:
        log = pd.read_sql("SELECT * FROM traces ORDER BY ts DESC", db)
    if log.empty:
        st.write("No questions yet.")
    else:
        a, b = st.columns(2)
        a.metric("Questions", len(log)); b.metric("p95 latency (ms)", round(log.latency_ms.quantile(.95), 1))
        st.bar_chart(log.status.value_counts()); st.dataframe(log)
with kb:
    st.dataframe(pd.DataFrame([{"title": c.title, "section": c.section, "text": c.text}
                               for c in bot.retriever.chunks if role in c.roles]))
