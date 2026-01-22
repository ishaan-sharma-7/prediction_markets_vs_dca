"""
Bitcoin Spot Price Collector
Fetches hourly BTC/USD prices from CoinGecko API for the same period as Kalshi data.
"""

import os
import json
import time
import requests
from datetime import datetime, timezone

DATA_DIR = os.path.join(os.path.dirname(__file__), "kalshi_data")


def get_kalshi_timestamp_range(kalshi_file):
    """Extract timestamp range from Kalshi JSON file"""
    with open(kalshi_file, "r") as f:
        data = json.load(f)

    # Get from params
    start_str = data["params"]["start"]
    end_str = data["params"]["end"]

    start_dt = datetime.fromisoformat(start_str.replace("Z", "+00:00"))
    end_dt = datetime.fromisoformat(end_str.replace("Z", "+00:00"))

    return int(start_dt.timestamp()), int(end_dt.timestamp())


def fetch_btc_prices_coingecko(start_ts, end_ts):
    """
    Fetch BTC hourly prices from CoinGecko.
    Free API: /coins/{id}/market_chart/range
    Returns hourly data for ranges > 1 day and < 90 days.
    """
    url = "https://api.coingecko.com/api/v3/coins/bitcoin/market_chart/range"
    params = {
        "vs_currency": "usd",
        "from": start_ts,
        "to": end_ts
    }

    print(f"Fetching BTC prices from CoinGecko...")
    print(f"  Range: {datetime.fromtimestamp(start_ts, tz=timezone.utc)} to {datetime.fromtimestamp(end_ts, tz=timezone.utc)}")

    resp = requests.get(url, params=params)
    resp.raise_for_status()
    data = resp.json()

    # CoinGecko returns: {"prices": [[timestamp_ms, price], ...], "market_caps": [...], "total_volumes": [...]}
    prices = []
    for ts_ms, price in data.get("prices", []):
        ts = int(ts_ms / 1000)
        prices.append({
            "timestamp": ts,
            "datetime": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(),
            "price": price
        })

    return prices


def save_btc_prices(prices, filename="btc_spot_prices.json"):
    """Save BTC prices to JSON"""
    filepath = os.path.join(DATA_DIR, filename)

    output = {
        "source": "coingecko",
        "currency": "USD",
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "count": len(prices),
        "prices": prices
    }

    with open(filepath, "w") as f:
        json.dump(output, f, indent=2)

    return filepath


def main(kalshi_file=None):
    """Main: extract range from Kalshi data, fetch BTC prices"""
    if kalshi_file is None:
        # Find most recent Kalshi file
        files = [f for f in os.listdir(DATA_DIR) if f.startswith("btc_historical_")]
        if not files:
            print("No Kalshi data files found")
            return
        kalshi_file = os.path.join(DATA_DIR, sorted(files)[-1])

    print(f"Using Kalshi file: {kalshi_file}")

    # Get timestamp range
    start_ts, end_ts = get_kalshi_timestamp_range(kalshi_file)
    print(f"Timestamp range: {start_ts} to {end_ts}")

    # Fetch BTC prices
    prices = fetch_btc_prices_coingecko(start_ts, end_ts)
    print(f"Got {len(prices)} price points")

    # Save
    filepath = save_btc_prices(prices)
    print(f"Saved to {filepath}")

    return prices


if __name__ == "__main__":
    main()
