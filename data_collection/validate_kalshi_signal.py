"""
Kalshi Signal Validation Analysis
Tests whether Kalshi prediction market data can predict Bitcoin price movements.

Tests:
1. Lead/lag correlation analysis (-12 to +12 hours)
2. Velocity prediction (probability change rate vs future returns)
3. Stabilization hypothesis (low vs high Kalshi volatility periods)
4. Multi-strike divergence (spread between strikes predicts movement)
5. Visual inspection plots (weekly windows)
"""

import os
import json
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

DATA_DIR = os.path.join(os.path.dirname(__file__), "kalshi_data")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "validation_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_kalshi_data(filepath):
    """Load and parse Kalshi candlestick data into DataFrames"""
    with open(filepath, "r") as f:
        data = json.load(f)

    markets = {}
    for market in data["markets"]:
        ticker = market["ticker"]
        candlesticks = market.get("candlesticks", [])

        if not candlesticks:
            continue

        rows = []
        for c in candlesticks:
            ts = c["end_period_ts"]
            # Use yes_bid close as probability (cents, 0-100)
            yes_bid_close = c.get("yes_bid", {}).get("close")
            yes_ask_close = c.get("yes_ask", {}).get("close")
            volume = c.get("volume", 0)

            # Calculate midpoint probability
            if yes_bid_close is not None and yes_ask_close is not None:
                midpoint = (yes_bid_close + yes_ask_close) / 2
            elif yes_bid_close is not None:
                midpoint = yes_bid_close
            elif yes_ask_close is not None:
                midpoint = yes_ask_close
            else:
                midpoint = None

            rows.append({
                "timestamp": ts,
                "datetime": datetime.fromtimestamp(ts, tz=timezone.utc),
                "yes_bid": yes_bid_close,
                "yes_ask": yes_ask_close,
                "probability": midpoint,  # In cents (0-100)
                "volume": volume
            })

        df = pd.DataFrame(rows)
        df = df.set_index("datetime").sort_index()
        markets[ticker] = df

    return markets, data.get("event", {})


def load_btc_prices(filepath):
    """Load BTC spot prices into DataFrame"""
    with open(filepath, "r") as f:
        data = json.load(f)

    rows = []
    for p in data["prices"]:
        rows.append({
            "timestamp": p["timestamp"],
            "datetime": datetime.fromisoformat(p["datetime"]),
            "btc_price": p["price"]
        })

    df = pd.DataFrame(rows)
    df = df.set_index("datetime").sort_index()
    return df


def merge_data(kalshi_markets, btc_df, primary_market=None):
    """Merge Kalshi and BTC data on hourly timestamps"""
    # Pick highest volume market if not specified
    if primary_market is None:
        volumes = {k: v["volume"].sum() for k, v in kalshi_markets.items()}
        primary_market = max(volumes, key=volumes.get)

    kalshi_df = kalshi_markets[primary_market].copy()

    # Resample BTC to hourly (use last price in hour)
    btc_hourly = btc_df.resample("1h").last()

    # Merge on datetime index
    merged = kalshi_df.join(btc_hourly[["btc_price"]], how="inner")
    merged = merged.dropna(subset=["btc_price", "probability"])

    return merged, primary_market


def calculate_returns(df, periods=[1, 3, 6, 12, 24]):
    """Calculate BTC returns at various horizons"""
    for p in periods:
        df[f"btc_return_{p}h"] = df["btc_price"].pct_change(p).shift(-p) * 100
    return df


def calculate_probability_changes(df, periods=[1, 3, 6, 12, 24]):
    """Calculate probability changes (velocity)"""
    for p in periods:
        df[f"prob_change_{p}h"] = df["probability"].diff(p)
    return df


# =============================================================================
# TEST 1: Lead/Lag Correlation Analysis
# =============================================================================
def test_lead_lag_correlation(merged_df, max_lag=12):
    """
    Test if Kalshi probability changes lead or lag Bitcoin returns.
    Negative lag = Kalshi leads BTC (predictive)
    Positive lag = Kalshi lags BTC (reactive)
    """
    results = []

    # Calculate 1-hour probability change and 1-hour BTC return
    prob_change = merged_df["probability"].diff()
    btc_return = merged_df["btc_price"].pct_change() * 100

    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            # Kalshi leads: compare prob_change[t] with btc_return[t + |lag|]
            shifted_return = btc_return.shift(lag)
        else:
            # Kalshi lags: compare prob_change[t] with btc_return[t - lag]
            shifted_return = btc_return.shift(lag)

        # Drop NaN and calculate correlation
        valid = pd.DataFrame({"prob": prob_change, "ret": shifted_return}).dropna()

        if len(valid) < 10:
            continue

        corr, pval = stats.pearsonr(valid["prob"], valid["ret"])
        results.append({
            "lag_hours": lag,
            "correlation": corr,
            "p_value": pval,
            "significant": pval < 0.05,
            "n_observations": len(valid),
            "interpretation": "Kalshi LEADS BTC" if lag < 0 else ("Kalshi LAGS BTC" if lag > 0 else "Contemporaneous")
        })

    return pd.DataFrame(results)


# =============================================================================
# TEST 2: Velocity Prediction Test
# =============================================================================
def test_velocity_prediction(merged_df):
    """
    Test if rate of probability change predicts future BTC returns.
    """
    horizons = [1, 3, 6, 12, 24]
    results = []

    # Calculate probability velocity (1-hour change rate)
    prob_velocity = merged_df["probability"].diff()

    for h in horizons:
        future_return = merged_df["btc_price"].pct_change(h).shift(-h) * 100

        valid = pd.DataFrame({"velocity": prob_velocity, "future_ret": future_return}).dropna()

        if len(valid) < 10:
            continue

        corr, pval = stats.pearsonr(valid["velocity"], valid["future_ret"])
        results.append({
            "horizon_hours": h,
            "correlation": corr,
            "p_value": pval,
            "significant": pval < 0.05,
            "n_observations": len(valid)
        })

    return pd.DataFrame(results)


# =============================================================================
# TEST 3: Stabilization Hypothesis Test
# =============================================================================
def test_stabilization_hypothesis(merged_df, window=6):
    """
    Compare average BTC price behavior during low vs high Kalshi volatility periods.
    Hypothesis: Low Kalshi volatility = more stable BTC prices.
    """
    # Calculate rolling std of probability (6-hour window)
    prob_volatility = merged_df["probability"].rolling(window).std()

    # Calculate BTC volatility (absolute returns)
    btc_volatility = merged_df["btc_price"].pct_change().abs() * 100

    # Split into low/high volatility periods
    median_vol = prob_volatility.median()

    low_vol_periods = prob_volatility <= median_vol
    high_vol_periods = prob_volatility > median_vol

    low_vol_btc = btc_volatility[low_vol_periods].dropna()
    high_vol_btc = btc_volatility[high_vol_periods].dropna()

    # T-test: is BTC volatility different?
    if len(low_vol_btc) > 5 and len(high_vol_btc) > 5:
        t_stat, t_pval = stats.ttest_ind(low_vol_btc, high_vol_btc)
    else:
        t_stat, t_pval = np.nan, np.nan

    # Correlation between Kalshi vol and BTC vol
    valid = pd.DataFrame({"kalshi_vol": prob_volatility, "btc_vol": btc_volatility}).dropna()
    if len(valid) > 10:
        vol_corr, vol_pval = stats.pearsonr(valid["kalshi_vol"], valid["btc_vol"])
    else:
        vol_corr, vol_pval = np.nan, np.nan

    return {
        "low_kalshi_vol_btc_volatility_mean": low_vol_btc.mean(),
        "high_kalshi_vol_btc_volatility_mean": high_vol_btc.mean(),
        "t_statistic": t_stat,
        "t_test_pvalue": t_pval,
        "volatility_correlation": vol_corr,
        "volatility_corr_pvalue": vol_pval,
        "n_low_vol_periods": len(low_vol_btc),
        "n_high_vol_periods": len(high_vol_btc)
    }


# =============================================================================
# TEST 4: Multi-Strike Divergence Analysis
# =============================================================================
def test_multistrike_divergence(kalshi_markets, btc_df):
    """
    Test if spread between different strike prices predicts BTC movement.
    E.g., if 80k probability rises faster than 70k, does BTC fall?
    """
    # Get market tickers sorted by strike
    tickers = sorted(kalshi_markets.keys())

    if len(tickers) < 2:
        return {"error": "Need at least 2 markets for divergence analysis"}

    # Extract strike prices from tickers
    def extract_strike(ticker):
        # e.g., "KXBTCMINY-27JAN01-80000.00" -> 80000
        parts = ticker.split("-")
        try:
            return float(parts[-1])
        except:
            return None

    strikes = {t: extract_strike(t) for t in tickers}
    strikes = {k: v for k, v in strikes.items() if v is not None}

    if len(strikes) < 2:
        return {"error": "Could not extract strikes from tickers"}

    sorted_tickers = sorted(strikes.keys(), key=lambda x: strikes[x])

    results = []

    # Compare adjacent strike pairs
    for i in range(len(sorted_tickers) - 1):
        lower_ticker = sorted_tickers[i]
        higher_ticker = sorted_tickers[i + 1]

        lower_strike = strikes[lower_ticker]
        higher_strike = strikes[higher_ticker]

        lower_df = kalshi_markets[lower_ticker]
        higher_df = kalshi_markets[higher_ticker]

        # Merge the two markets
        combined = lower_df[["probability"]].join(
            higher_df[["probability"]],
            lsuffix="_lower",
            rsuffix="_higher",
            how="inner"
        )

        # Calculate spread: higher strike prob - lower strike prob
        combined["spread"] = combined["probability_higher"] - combined["probability_lower"]
        combined["spread_change"] = combined["spread"].diff()

        # Merge with BTC
        btc_hourly = btc_df.resample("1h").last()
        combined = combined.join(btc_hourly[["btc_price"]], how="inner")
        combined["btc_return_1h"] = combined["btc_price"].pct_change().shift(-1) * 100

        valid = combined[["spread_change", "btc_return_1h"]].dropna()

        if len(valid) < 10:
            continue

        corr, pval = stats.pearsonr(valid["spread_change"], valid["btc_return_1h"])

        results.append({
            "lower_strike": lower_strike,
            "higher_strike": higher_strike,
            "spread_vs_return_corr": corr,
            "p_value": pval,
            "significant": pval < 0.05,
            "n_observations": len(valid),
            "interpretation": "Spread widening predicts BTC movement" if abs(corr) > 0.1 else "No clear relationship"
        })

    return results


# =============================================================================
# TEST 5: Visual Inspection Plots
# =============================================================================
def create_weekly_plots(merged_df, output_dir):
    """
    Create weekly visualization plots showing BTC price, Kalshi probability,
    probability velocity, and volume side by side.
    """
    # Calculate derived metrics
    merged_df = merged_df.copy()
    merged_df["prob_velocity"] = merged_df["probability"].diff()
    merged_df["prob_vol_6h"] = merged_df["probability"].rolling(6).std()

    # Split into weeks
    merged_df["week"] = merged_df.index.isocalendar().week

    weeks = merged_df["week"].unique()

    plot_files = []

    for week_num in weeks:
        week_data = merged_df[merged_df["week"] == week_num]

        if len(week_data) < 24:  # Skip weeks with less than a day of data
            continue

        fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)

        # Plot 1: BTC Price
        ax1 = axes[0]
        ax1.plot(week_data.index, week_data["btc_price"], color="orange", linewidth=1.5)
        ax1.set_ylabel("BTC Price (USD)")
        ax1.set_title(f"Week {week_num}: BTC Price vs Kalshi Signals")
        ax1.grid(True, alpha=0.3)

        # Plot 2: Kalshi Probability
        ax2 = axes[1]
        ax2.plot(week_data.index, week_data["probability"], color="blue", linewidth=1.5)
        ax2.set_ylabel("Kalshi Probability (cents)")
        ax2.axhline(y=50, color="gray", linestyle="--", alpha=0.5)
        ax2.grid(True, alpha=0.3)

        # Plot 3: Probability Velocity
        ax3 = axes[2]
        ax3.bar(week_data.index, week_data["prob_velocity"], color="green", alpha=0.7, width=0.03)
        ax3.axhline(y=0, color="gray", linestyle="-", alpha=0.5)
        ax3.set_ylabel("Prob Velocity (Δ/hour)")
        ax3.grid(True, alpha=0.3)

        # Plot 4: Volume
        ax4 = axes[3]
        ax4.bar(week_data.index, week_data["volume"], color="purple", alpha=0.7, width=0.03)
        ax4.set_ylabel("Volume")
        ax4.set_xlabel("Date")
        ax4.grid(True, alpha=0.3)

        # Format x-axis
        ax4.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:00"))
        ax4.xaxis.set_major_locator(mdates.DayLocator())
        plt.xticks(rotation=45)

        plt.tight_layout()

        filename = f"week_{week_num}_analysis.png"
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close()

        plot_files.append(filepath)
        print(f"  Saved {filename}")

    return plot_files


def create_correlation_heatmap(lead_lag_results, output_dir):
    """Create heatmap of lead/lag correlations"""
    fig, ax = plt.subplots(figsize=(12, 4))

    lags = lead_lag_results["lag_hours"].values
    corrs = lead_lag_results["correlation"].values
    pvals = lead_lag_results["p_value"].values

    colors = ["green" if p < 0.05 else "lightgray" for p in pvals]

    bars = ax.bar(lags, corrs, color=colors, edgecolor="black", alpha=0.8)

    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.axhline(y=0.20, color="red", linestyle="--", alpha=0.5, label="Target threshold (0.20)")
    ax.axhline(y=-0.20, color="red", linestyle="--", alpha=0.5)
    ax.axvline(x=0, color="gray", linestyle="-", alpha=0.5)

    ax.set_xlabel("Lag (hours) - Negative = Kalshi LEADS BTC")
    ax.set_ylabel("Correlation")
    ax.set_title("Lead/Lag Correlation: Kalshi Probability Change vs BTC Returns\n(Green = p < 0.05)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    filepath = os.path.join(output_dir, "lead_lag_correlation.png")
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()

    return filepath


# =============================================================================
# MAIN ANALYSIS
# =============================================================================
def run_validation_analysis(kalshi_file=None, btc_file=None):
    """Run all validation tests and generate report"""

    # Find files if not specified
    if kalshi_file is None:
        files = [f for f in os.listdir(DATA_DIR) if f.startswith("btc_historical_")]
        kalshi_file = os.path.join(DATA_DIR, sorted(files)[-1])

    if btc_file is None:
        btc_file = os.path.join(DATA_DIR, "btc_spot_prices.json")

    print(f"Loading Kalshi data: {kalshi_file}")
    kalshi_markets, event_info = load_kalshi_data(kalshi_file)
    print(f"  Loaded {len(kalshi_markets)} markets")

    print(f"Loading BTC prices: {btc_file}")
    btc_df = load_btc_prices(btc_file)
    print(f"  Loaded {len(btc_df)} price points")

    print("\nMerging data...")
    merged_df, primary_market = merge_data(kalshi_markets, btc_df)
    print(f"  Primary market: {primary_market}")
    print(f"  Merged observations: {len(merged_df)}")

    results = {
        "analysis_time": datetime.now(timezone.utc).isoformat(),
        "kalshi_file": kalshi_file,
        "btc_file": btc_file,
        "primary_market": primary_market,
        "n_observations": len(merged_df),
        "date_range": {
            "start": merged_df.index.min().isoformat(),
            "end": merged_df.index.max().isoformat()
        }
    }

    # TEST 1: Lead/Lag Correlation
    print("\n" + "=" * 60)
    print("TEST 1: Lead/Lag Correlation Analysis")
    print("=" * 60)
    lead_lag_df = test_lead_lag_correlation(merged_df)
    results["test1_lead_lag"] = lead_lag_df.to_dict(orient="records")

    # Find best predictive lag (negative lags where Kalshi leads)
    predictive = lead_lag_df[lead_lag_df["lag_hours"] < 0]
    if len(predictive) > 0:
        best_pred = predictive.loc[predictive["correlation"].abs().idxmax()]
        print(f"\nBest predictive lag: {best_pred['lag_hours']}h")
        print(f"  Correlation: {best_pred['correlation']:.4f}")
        print(f"  P-value: {best_pred['p_value']:.4f}")
        print(f"  Significant: {best_pred['significant']}")

    # Show all lags
    print("\nAll lag correlations:")
    for _, row in lead_lag_df.iterrows():
        sig = "*" if row["significant"] else " "
        print(f"  Lag {row['lag_hours']:+3d}h: r={row['correlation']:+.4f} p={row['p_value']:.4f} {sig}")

    # TEST 2: Velocity Prediction
    print("\n" + "=" * 60)
    print("TEST 2: Velocity Prediction Test")
    print("=" * 60)
    velocity_df = test_velocity_prediction(merged_df)
    results["test2_velocity"] = velocity_df.to_dict(orient="records")

    print("\nProbability velocity vs future BTC returns:")
    for _, row in velocity_df.iterrows():
        sig = "*" if row["significant"] else " "
        print(f"  {row['horizon_hours']:2d}h horizon: r={row['correlation']:+.4f} p={row['p_value']:.4f} {sig}")

    # TEST 3: Stabilization Hypothesis
    print("\n" + "=" * 60)
    print("TEST 3: Stabilization Hypothesis Test")
    print("=" * 60)
    stab_results = test_stabilization_hypothesis(merged_df)
    results["test3_stabilization"] = stab_results

    print(f"\nBTC volatility during LOW Kalshi volatility: {stab_results['low_kalshi_vol_btc_volatility_mean']:.4f}%")
    print(f"BTC volatility during HIGH Kalshi volatility: {stab_results['high_kalshi_vol_btc_volatility_mean']:.4f}%")
    print(f"T-test p-value: {stab_results['t_test_pvalue']:.4f}")
    print(f"Volatility correlation: {stab_results['volatility_correlation']:.4f} (p={stab_results['volatility_corr_pvalue']:.4f})")

    # TEST 4: Multi-Strike Divergence
    print("\n" + "=" * 60)
    print("TEST 4: Multi-Strike Divergence Analysis")
    print("=" * 60)
    divergence_results = test_multistrike_divergence(kalshi_markets, btc_df)
    results["test4_divergence"] = divergence_results

    if isinstance(divergence_results, list):
        for r in divergence_results:
            sig = "*" if r["significant"] else " "
            print(f"  {int(r['lower_strike']):,} vs {int(r['higher_strike']):,}: r={r['spread_vs_return_corr']:+.4f} p={r['p_value']:.4f} {sig}")
    else:
        print(f"  {divergence_results}")

    # TEST 5: Visual Plots
    print("\n" + "=" * 60)
    print("TEST 5: Visual Inspection Plots")
    print("=" * 60)
    print("Generating weekly analysis plots...")
    plot_files = create_weekly_plots(merged_df, OUTPUT_DIR)
    results["test5_plots"] = plot_files

    print("\nGenerating correlation heatmap...")
    heatmap_file = create_correlation_heatmap(lead_lag_df, OUTPUT_DIR)
    results["correlation_heatmap"] = heatmap_file

    # ==========================================================================
    # SUMMARY & RECOMMENDATION
    # ==========================================================================
    print("\n" + "=" * 60)
    print("SUMMARY & RECOMMENDATION")
    print("=" * 60)

    # Check if any predictive signals meet threshold
    threshold_corr = 0.20
    threshold_pval = 0.05

    predictive_signals = lead_lag_df[
        (lead_lag_df["lag_hours"] < 0) &
        (lead_lag_df["correlation"].abs() >= threshold_corr) &
        (lead_lag_df["p_value"] < threshold_pval)
    ]

    velocity_signals = velocity_df[
        (velocity_df["correlation"].abs() >= threshold_corr) &
        (velocity_df["p_value"] < threshold_pval)
    ]

    has_predictive_signal = len(predictive_signals) > 0 or len(velocity_signals) > 0

    recommendation = {
        "meets_threshold": has_predictive_signal,
        "n_significant_predictive_lags": len(predictive_signals),
        "n_significant_velocity_horizons": len(velocity_signals),
        "threshold_correlation": threshold_corr,
        "threshold_pvalue": threshold_pval
    }

    if has_predictive_signal:
        print("\n✓ SIGNAL DETECTED: Predictive correlations meet threshold!")
        print(f"  - {len(predictive_signals)} significant predictive lags found")
        print(f"  - {len(velocity_signals)} significant velocity horizons found")
        print("\n  RECOMMENDATION: Continue hourly data collection")
    else:
        print("\n✗ NO SIGNIFICANT SIGNAL: Correlations below threshold")
        print(f"  - Max predictive correlation: {predictive['correlation'].abs().max():.4f}" if len(predictive) > 0 else "  - No predictive lags tested")
        print(f"  - Required: |r| >= {threshold_corr} with p < {threshold_pval}")
        print("\n  RECOMMENDATION: Insufficient evidence to continue collection")
        print("  Consider: longer time period, different markets, or alternative data sources")

    results["recommendation"] = recommendation

    # Save full results
    results_file = os.path.join(OUTPUT_DIR, "validation_report.json")
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nFull report saved to: {results_file}")

    # Save text summary
    summary_file = os.path.join(OUTPUT_DIR, "validation_summary.txt")
    with open(summary_file, "w") as f:
        f.write("KALSHI SIGNAL VALIDATION SUMMARY\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Analysis Date: {results['analysis_time']}\n")
        f.write(f"Data Range: {results['date_range']['start']} to {results['date_range']['end']}\n")
        f.write(f"Observations: {results['n_observations']}\n")
        f.write(f"Primary Market: {results['primary_market']}\n\n")

        f.write("TEST 1: Lead/Lag Correlation\n")
        f.write("-" * 40 + "\n")
        for _, row in lead_lag_df.iterrows():
            sig = "*" if row["significant"] else " "
            f.write(f"Lag {row['lag_hours']:+3d}h: r={row['correlation']:+.4f} p={row['p_value']:.4f} {sig}\n")

        f.write("\nTEST 2: Velocity Prediction\n")
        f.write("-" * 40 + "\n")
        for _, row in velocity_df.iterrows():
            sig = "*" if row["significant"] else " "
            f.write(f"{row['horizon_hours']:2d}h horizon: r={row['correlation']:+.4f} p={row['p_value']:.4f} {sig}\n")

        f.write("\nTEST 3: Stabilization Hypothesis\n")
        f.write("-" * 40 + "\n")
        f.write(f"BTC vol during LOW Kalshi vol: {stab_results['low_kalshi_vol_btc_volatility_mean']:.4f}%\n")
        f.write(f"BTC vol during HIGH Kalshi vol: {stab_results['high_kalshi_vol_btc_volatility_mean']:.4f}%\n")
        f.write(f"T-test p-value: {stab_results['t_test_pvalue']:.4f}\n")

        f.write("\nTEST 4: Multi-Strike Divergence\n")
        f.write("-" * 40 + "\n")
        if isinstance(divergence_results, list):
            for r in divergence_results:
                sig = "*" if r["significant"] else " "
                f.write(f"{int(r['lower_strike']):,} vs {int(r['higher_strike']):,}: r={r['spread_vs_return_corr']:+.4f} p={r['p_value']:.4f} {sig}\n")

        f.write("\n" + "=" * 60 + "\n")
        f.write("RECOMMENDATION\n")
        f.write("=" * 60 + "\n")
        if has_predictive_signal:
            f.write("✓ SIGNAL DETECTED - Continue data collection\n")
        else:
            f.write("✗ NO SIGNIFICANT SIGNAL - Insufficient evidence\n")

    print(f"Text summary saved to: {summary_file}")

    return results


if __name__ == "__main__":
    run_validation_analysis()
