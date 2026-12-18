import os
import json
import requests
import numpy as np
import pandas as pd
import yfinance as yf

from dotenv import load_dotenv
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.dummy import DummyRegressor
from joblib import dump

load_dotenv()

TICKERS = {
    "0005.HK": "HSBC Holdings",
    "0700.HK": "Tencent",
    "9988.HK": "Alibaba",
    "3690.HK": "Meituan",
    "1810.HK": "Xiaomi",
}

analyzer = SentimentIntensityAnalyzer()


def ensure_output_dirs():
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)


def demo_posts():
    """Clearly labelled synthetic examples; these are not live scraped posts."""
    examples = [
        ("LIHKG", "Tencent earnings outlook looks positive", 45, 1200, 2100),
        ("Telegram", "Hong Kong tech stocks may rally", 28, 700, 950),
        ("LIHKG", "Concerned about market volatility and selling pressure", 12, 350, 500),
        ("Telegram", "Company growth and revenue outlook seem strong", 36, 900, 1500),
        ("LIHKG", "Stock price may fall after weak news", 8, 210, 320),
    ]

    rows = []
    for ticker, name in TICKERS.items():
        for j, (source, text, likes, views, followers) in enumerate(examples):
            rows.append({
                "ticker": ticker,
                "asset": name,
                "source": source,
                "timestamp": pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=j + 1),
                "text": text,
                "likes": likes,
                "views": views,
                "reposts": max(1, likes // 3),
                "followers": followers,
                "data_mode": "SYNTHETIC DEMO",
            })
    return pd.DataFrame(rows)


def apify_posts():
    """Run a configured Apify actor; Actor output may need field mapping."""
    token = os.getenv("APIFY_TOKEN")
    actor = os.getenv("APIFY_ACTOR_ID")
    actor_input = os.getenv("APIFY_ACTOR_INPUT_JSON")

    if not token or not actor or not actor_input:
        raise RuntimeError(
            "Set APIFY_TOKEN, APIFY_ACTOR_ID, and APIFY_ACTOR_INPUT_JSON in .env"
        )

    payload = json.loads(actor_input)
    response = requests.post(
        f"https://api.apify.com/v2/acts/{actor}/runs",
        params={"token": token, "waitForFinish": 60},
        json=payload,
        timeout=90,
    )
    response.raise_for_status()
    run_data = response.json()["data"]
    dataset_id = run_data["defaultDatasetId"]

    items_response = requests.get(
        f"https://api.apify.com/v2/datasets/{dataset_id}/items",
        params={"token": token, "format": "json"},
        timeout=60,
    )
    items_response.raise_for_status()
    df = pd.DataFrame(items_response.json())

    if "text" not in df.columns:
        for candidate in ["postText", "content", "message"]:
            if candidate in df.columns:
                df["text"] = df[candidate]
                break

    if "text" not in df.columns:
        raise RuntimeError(
            "Apify Actor output has no recognized text field. "
            "Map its schema in apify_posts()."
        )

    if "ticker" not in df.columns:
        df["ticker"] = os.getenv("APIFY_DEFAULT_TICKER", "0700.HK")

    df["ticker"] = df["ticker"].astype(str)
    if "timestamp" not in df.columns:
        for candidate in ["createdAt", "created_at", "publishedAt", "date"]:
            if candidate in df.columns:
                df["timestamp"] = df[candidate]
                break
    if "timestamp" not in df.columns:
        df["timestamp"] = pd.Timestamp.now(tz="UTC")

    df["asset"] = df["ticker"].map(TICKERS).fillna("Unknown")
    df["source"] = os.getenv("SOCIAL_SOURCE_NAME", "Apify source")
    df["data_mode"] = "LIVE APIFY"
    return df


def exa_news():
    """Fetch news through Exa when an API key is configured."""
    key = os.getenv("EXA_API_KEY")
    rows = []

    if not key:
        return pd.DataFrame(
            columns=["ticker", "news_text", "news_score", "news_url", "news_mode"]
        )

    for ticker, name in TICKERS.items():
        try:
            response = requests.post(
                "https://api.exa.ai/search",
                headers={
                    "x-api-key": key,
                    "Content-Type": "application/json",
                },
                json={
                    "query": f"latest financial news {name} Hong Kong stock",
                    "numResults": 5,
                    "type": "auto",
                    "contents": {"text": {"maxCharacters": 1200}},
                },
                timeout=30,
            )
            response.raise_for_status()

            for item in response.json().get("results", []):
                text = (
                    str(item.get("title", "")) + " " +
                    str(item.get("text", ""))
                ).strip()
                score = analyzer.polarity_scores(text)["compound"]
                rows.append({
                    "ticker": ticker,
                    "news_text": text,
                    "news_score": score,
                    "news_url": item.get("url", ""),
                    "news_mode": "LIVE EXA",
                })

        except Exception as exc:
            rows.append({
                "ticker": ticker,
                "news_text": f"Exa error: {exc}",
                "news_score": 0.0,
                "news_url": "",
                "news_mode": "API ERROR",
            })

    return pd.DataFrame(rows)


def price_data():
    """Download historical daily prices for the configured Hong Kong tickers."""
    rows = []

    for ticker, name in TICKERS.items():
        try:
            prices = yf.download(
                ticker,
                period="2y",
                interval="1d",
                auto_adjust=True,
                progress=False,
            )
            if prices.empty:
                continue

            if isinstance(prices.columns, pd.MultiIndex):
                prices.columns = prices.columns.get_level_values(0)

            prices = prices.reset_index()
            if "Date" not in prices.columns and "Datetime" in prices.columns:
                prices = prices.rename(columns={"Datetime": "Date"})

            prices["ticker"] = ticker
            prices["asset"] = name
            rows.append(prices)

        except Exception as exc:
            print(f"Price download failed for {ticker}: {exc}")

    if not rows:
        raise RuntimeError(
            "Yahoo Finance price download failed. Check internet/ticker availability."
        )

    result = pd.concat(rows, ignore_index=True)

    # Ensure expected price columns exist and are numeric.
    for col in ["Close", "High", "Low", "Volume"]:
        if col not in result.columns:
            result[col] = np.nan
        result[col] = pd.to_numeric(result[col], errors="coerce")

    return result


def run_pipeline(live=False):
    ensure_output_dirs()

    apify_error = ""
    try:
        posts = apify_posts() if live else demo_posts()

        if live:
            posts["ticker"] = posts.get(
                "ticker", pd.Series(index=posts.index, dtype=str)
            ).astype(str)
            posts["asset"] = posts["ticker"].map(TICKERS).fillna("Unknown")
            posts["text"] = posts["text"].fillna("").astype(str)

            for col in ["likes", "views", "reposts", "followers"]:
                if col not in posts.columns:
                    posts[col] = 0

            if "source" not in posts.columns:
                posts["source"] = "Apify source"

    except Exception as exc:
        posts = demo_posts()
        posts["data_mode"] = "SYNTHETIC DEMO (Apify unavailable)"
        apify_error = str(exc)

    posts["sentiment"] = posts["text"].apply(
        lambda value: analyzer.polarity_scores(str(value))["compound"]
    )
    posts["timestamp"] = pd.to_datetime(
        posts.get("timestamp", pd.Timestamp.now(tz="UTC")),
        utc=True,
        errors="coerce",
    )
    posts["date"] = posts["timestamp"].dt.date
    posts.to_csv("data/social_posts.csv", index=False)

    news = exa_news()
    news.to_csv("data/news.csv", index=False)

    prices = price_data()
    prices.to_csv("data/prices.csv", index=False)

    # Group social data and explicitly restore ticker as a regular column.
    social = posts.groupby("ticker").agg(
        mentions=("text", "count"),
        sentiment=("sentiment", "mean"),
        positive_ratio=("sentiment", lambda x: (x > 0.05).mean()),
        negative_ratio=("sentiment", lambda x: (x < -0.05).mean()),
        sources=("source", lambda x: ", ".join(sorted(set(map(str, x))))),
    ).reset_index()

    if news.empty or "ticker" not in news.columns:
        news_summary = pd.DataFrame({
            "ticker": list(TICKERS.keys()),
            "news_sentiment": 0.0,
            "news_count": 0,
        })
    else:
        news_summary = news.groupby("ticker").agg(
            news_sentiment=("news_score", "mean"),
            news_count=("news_score", "count"),
        ).reset_index()

    prices["Date"] = pd.to_datetime(prices["Date"], errors="coerce")
    latest = prices.sort_values("Date").groupby("ticker").tail(1)
    latest = latest[["ticker", "Close", "High", "Low"]].rename(
        columns={"Close": "current_price"}
    )

    report = (
        social.merge(news_summary, on="ticker", how="left")
        .merge(latest, on="ticker", how="left")
    )
    report["news_sentiment"] = report["news_sentiment"].fillna(0)
    report["combined_sentiment"] = (
        0.6 * report["sentiment"] + 0.4 * report["news_sentiment"]
    )
    report["direction"] = np.where(
        report["combined_sentiment"] > 0.2,
        "Bullish",
        np.where(report["combined_sentiment"] < -0.2, "Bearish", "Neutral"),
    )
    report["support"] = report["Low"]
    report["resistance"] = report["High"]

    # Price features and next-session target.
    prices = prices.sort_values(["ticker", "Date"])
    prices["daily_return"] = prices.groupby("ticker")["Close"].pct_change()
    prices["next_return"] = (
        prices.groupby("ticker")["Close"].shift(-1) / prices["Close"] - 1
    )

    social_features = social[
        ["ticker", "sentiment", "mentions", "positive_ratio", "negative_ratio"]
    ]
    features = prices.merge(social_features, on="ticker", how="left")
    features = features.merge(news_summary, on="ticker", how="left")

    for col in [
        "sentiment", "news_sentiment", "mentions",
        "positive_ratio", "negative_ratio",
    ]:
        features[col] = features[col].fillna(0)

    cols = [
        "sentiment", "news_sentiment", "mentions",
        "positive_ratio", "negative_ratio", "Volume", "daily_return",
    ]
    features = features.dropna(subset=cols + ["next_return"])

    evaluation = "Not enough historical rows to evaluate."
    if len(features) > 40:
        cutoff = features["Date"].quantile(0.8)
        train = features[features["Date"] <= cutoff]
        test = features[features["Date"] > cutoff]

        if len(train) > 20 and len(test) > 5:
            model = RandomForestRegressor(
                n_estimators=100,
                max_depth=5,
                random_state=42,
            )
            model.fit(train[cols], train["next_return"])
            predictions = model.predict(test[cols])

            baseline = DummyRegressor(strategy="constant", constant=0)
            baseline.fit(train[cols], train["next_return"])
            baseline_predictions = baseline.predict(test[cols])

            evaluation = (
                f"Chronological holdout MAE (return): "
                f"{mean_absolute_error(test['next_return'], predictions):.5f}; "
                f"zero-return baseline MAE: "
                f"{mean_absolute_error(test['next_return'], baseline_predictions):.5f}. "
                "Important: current sentiment is repeated across historical price rows, "
                "so this is a prototype evaluation, not valid historical sentiment backtesting."
            )

            dump(model, "models/random_forest.pkl")
            latest_rows = features.sort_values("Date").groupby("ticker").tail(1)
            latest_predictions = model.predict(latest_rows[cols])
            prediction_map = dict(zip(latest_rows["ticker"], latest_predictions))

            report["predicted_next_close"] = report.apply(
                lambda row: row["current_price"] * (
                    1 + prediction_map.get(row["ticker"], 0)
                ),
                axis=1,
            )

    if "predicted_next_close" not in report.columns:
        report["predicted_next_close"] = report["current_price"]

    report = report.sort_values(
        ["mentions", "combined_sentiment"],
        ascending=False,
    )
    report.to_csv("data/ticker_report.csv", index=False)

    note = (
        "Demo social posts are synthetic and clearly labelled. "
        "Exa news is live only when EXA_API_KEY is configured. "
        "Price data comes from Yahoo Finance. "
        "Predictions are experimental, not financial advice."
    )
    if apify_error:
        note += " Apify issue: " + apify_error

    return {
        "report": report,
        "features": features,
        "evaluation": evaluation,
        "note": note,
    }
