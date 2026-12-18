import streamlit as st
import pandas as pd
import plotly.express as px
from src.pipeline import run_pipeline

st.set_page_config(page_title="Hang Seng Sentiment Prediction Agent", layout="wide")
st.title("📈 Hang Seng Sentiment Price Prediction Agent")
st.caption("Social sentiment + financial news + historical prices | Research prototype")

with st.sidebar:
    st.header("Pipeline")
    st.write("Uses Apify, Exa, Yahoo Finance, VADER and Random Forest.")
    live = st.toggle("Attempt live API ingestion", value=False)
    st.warning("If live credentials or Actor input are missing, the pipeline will report this and use labelled demo data.")

if st.button("Run sentiment & prediction pipeline", type="primary"):
    with st.spinner("Collecting/processing data and training model..."):
        result = run_pipeline(live=live)
    st.session_state["result"] = result

if "result" in st.session_state:
    result = st.session_state["result"]
    report = result["report"]
    st.subheader("Asset ranking")
    st.dataframe(report, use_container_width=True)
    c1,c2,c3 = st.columns(3)
    c1.metric("Assets analysed", len(report))
    c2.metric("Total mentions", int(report["mentions"].sum()))
    c3.metric("Average sentiment", f'{report["sentiment"].mean():.3f}')
    st.plotly_chart(px.bar(report, x="ticker", y="sentiment", color="direction",
                           title="Social sentiment by ticker"), use_container_width=True)
    st.plotly_chart(px.bar(report, x="ticker", y="predicted_next_close",
                           title="Predicted next trading-day close (illustrative model)"),
                    use_container_width=True)
    st.subheader("Prediction evaluation")
    st.write(result["evaluation"])
    st.caption(result["note"])
    st.download_button("Download ticker report CSV", report.to_csv(index=False),
                       "ticker_report.csv", "text/csv")
    st.download_button("Download processed feature data CSV",
                       result["features"].to_csv(index=False),
                       "features.csv", "text/csv")
else:
    st.info("Click **Run sentiment & prediction pipeline** to generate the report.")
