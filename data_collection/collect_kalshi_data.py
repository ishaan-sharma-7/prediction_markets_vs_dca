"""
Kalshi BTC Contract Historical Data Collector
Fetches historical candlestick data (OHLCV) for BTC prediction markets.
Target: "How low will Bitcoin get this year?" (KXBTCMINY series)
"""

import os
import json
import time
import base64
import requests
from datetime import datetime, timezone
from dotenv import load_dotenv
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding

load_dotenv()

# Kalshi API config
API_BASE = "https://api.elections.kalshi.com/trade-api/v2"
KEY_ID = os.getenv("KALSHI_KEY_ID")
KEY_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "kalshi_private_key.pem")

# Target series/event
SERIES_TICKER = "KXBTCMINY"
EVENT_TICKER = "KXBTCMINY-27JAN01"

# Data storage
DATA_DIR = os.path.join(os.path.dirname(__file__), "kalshi_data")
os.makedirs(DATA_DIR, exist_ok=True)


def load_private_key():
    """Load RSA private key from PEM file"""
    with open(KEY_FILE, "rb") as f:
        return serialization.load_pem_private_key(f.read(), password=None)


def sign_request(method, path, timestamp):
    """
    Sign request using RSA-PSS.
    Message = timestamp + method + path (without query params)
    """
    private_key = load_private_key()
    message = f"{timestamp}{method}{path}".encode()

    signature = private_key.sign(
        message,
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=padding.PSS.MAX_LENGTH
        ),
        hashes.SHA256()
    )
    return base64.b64encode(signature).decode()


def get_headers(method, path):
    """Generate auth headers for Kalshi API"""
    timestamp = str(int(time.time() * 1000))
    signature = sign_request(method, path, timestamp)

    return {
        "KALSHI-ACCESS-KEY": KEY_ID,
        "KALSHI-ACCESS-TIMESTAMP": timestamp,
        "KALSHI-ACCESS-SIGNATURE": signature,
        "Content-Type": "application/json"
    }


def api_get(path, params=None):
    """Make authenticated GET request"""
    url = f"{API_BASE}{path}"
    headers = get_headers("GET", f"/trade-api/v2{path}")
    resp = requests.get(url, headers=headers, params=params)
    resp.raise_for_status()
    return resp.json()


def get_event_markets():
    """Fetch all markets (strike prices) for the BTC event"""
    data = api_get(f"/events/{EVENT_TICKER}")
    return {
        "event": data.get("event", {}),
        "markets": data.get("markets", [])
    }


def get_candlesticks(market_ticker, start_ts, end_ts, interval=60):
    """
    Fetch historical candlestick data for a market.
    interval: 1 (minute), 60 (hour), 1440 (day)
    """
    path = f"/series/{SERIES_TICKER}/markets/{market_ticker}/candlesticks"
    params = {
        "start_ts": int(start_ts),
        "end_ts": int(end_ts),
        "period_interval": interval
    }
    return api_get(path, params)


def collect_historical_data(start_date, end_date=None, interval=60):
    """
    Collect historical candlestick data for all BTC markets.
    start_date/end_date: datetime or "YYYY-MM-DD" string
    interval: 1, 60, or 1440 minutes
    """
    if isinstance(start_date, str):
        start_date = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    if end_date is None:
        end_date = datetime.now(timezone.utc)
    elif isinstance(end_date, str):
        end_date = datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)

    start_ts = int(start_date.timestamp())
    end_ts = int(end_date.timestamp())

    print(f"Fetching markets for {EVENT_TICKER}...")
    event_data = get_event_markets()
    markets = event_data["markets"]
    print(f"Found {len(markets)} markets")

    all_data = {
        "event": event_data["event"],
        "collection_time": datetime.now(timezone.utc).isoformat(),
        "params": {
            "start": start_date.isoformat(),
            "end": end_date.isoformat(),
            "interval_minutes": interval
        },
        "markets": []
    }

    for market in markets:
        ticker = market.get("ticker")
        print(f"  Fetching {ticker}...")

        market_data = {
            "ticker": ticker,
            "subtitle": market.get("subtitle"),
            "yes_bid": market.get("yes_bid"),
            "yes_ask": market.get("yes_ask"),
            "last_price": market.get("last_price"),
            "volume": market.get("volume"),
            "volume_24h": market.get("volume_24h"),
            "open_interest": market.get("open_interest"),
            "expiration_time": market.get("expiration_time"),
            "status": market.get("status"),
        }

        try:
            candle_resp = get_candlesticks(ticker, start_ts, end_ts, interval)
            candlesticks = candle_resp.get("candlesticks", [])
            market_data["candlesticks"] = candlesticks
            print(f"    Got {len(candlesticks)} candlesticks")
        except Exception as e:
            market_data["candlesticks"] = []
            market_data["error"] = str(e)
            print(f"    Error: {e}")

        all_data["markets"].append(market_data)

    return all_data


def save_data(data, filename=None):
    """Save collected data to JSON file"""
    if filename is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        filename = f"btc_historical_{timestamp}.json"

    filepath = os.path.join(DATA_DIR, filename)
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)

    return filepath


if __name__ == "__main__":
    # Collect hourly candlesticks for 2026
    data = collect_historical_data(
        start_date="2026-01-01",
        end_date=None,  # Now
        interval=60
    )

    filepath = save_data(data)
    print(f"\nSaved to {filepath}")
    print(f"Total markets: {len(data['markets'])}")
    total_candles = sum(len(m.get("candlesticks", [])) for m in data["markets"])
    print(f"Total candlesticks: {total_candles}")
