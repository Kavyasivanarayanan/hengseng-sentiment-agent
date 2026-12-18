# HengSeng Sentiment Price Prediction Agent

Python prototype combining social post sentiment, Exa news search, Yahoo Finance historical prices, ML next-day return prediction, and a Streamlit dashboard.

## Run
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## API configuration
Copy `.env.example` to `.env`. Set Exa and Apify credentials. Apify Actor input must match the selected Actor's documented schema and its output fields may require mapping in `src/pipeline.py`.

In dashboard, toggle live ingestion to attempt Apify. If unavailable, synthetic demo posts are used and labelled. Never represent synthetic posts as real scraped data.

## Sources
- Apify API client: https://docs.apify.com/api/client/python/docs/next/introduction/quick-start
- Exa Search API: https://docs.exa.ai/reference/search
- Yahoo Finance via yfinance (community library)
- VADER sentiment
- scikit-learn Random Forest
- Streamlit

## Method
Daily price data is used to form a next-trading-day return target. Features include social sentiment, news sentiment, mention count, positive/negative ratios, volume, and daily return. The prototype provides a chronological holdout metric.

## Limitations
The current social data window is only 10 days. This prototype uses the latest aggregated sentiment as a feature across historical price rows, which is NOT valid historical sentiment backtesting and can cause leakage/overstated model performance. Proper sentiment-based forecasting requires timestamped historical sentiment matched to each training date. Results are experimental, not financial advice. Social scraping depends on source access, Actor schema, API quotas, and platform terms.
