import datetime as dt
import io
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

IST = ZoneInfo("Asia/Kolkata")
NSE_HOME_URL = "https://www.nseindia.com"
NSE_NIFTY50_CSV_URL = (
    "https://nsearchives.nseindia.com/content/indices/ind_nifty50list.csv"
)

# Post-September 30, 2026 Nifty 50 constituents (50 tickers)
# Used if nsearchives.nseindia.com blocks the runner IP.
NIFTY_50_FALLBACK = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS", "AXISBANK.NS",
    "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS", "BEL.NS", "BHARTIARTL.NS",
    "BSE.NS", "CIPLA.NS", "COALINDIA.NS", "DRREDDY.NS", "EICHERMOT.NS",
    "ETERNAL.NS", "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS",
    "HINDALCO.NS", "HINDUNILVR.NS", "ICICIBANK.NS", "INDIGO.NS", "INFY.NS",
    "ITC.NS", "JIOFIN.NS", "JSWSTEEL.NS", "KOTAKBANK.NS", "LT.NS",
    "M&M.NS", "MARUTI.NS", "MAXHEALTH.NS", "NESTLEIND.NS", "NTPC.NS",
    "ONGC.NS", "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS", "SBIN.NS",
    "SHRIRAMFIN.NS", "SUNPHARMA.NS", "TATACONSUM.NS", "TATASTEEL.NS", "TCS.NS",
    "TECHM.NS", "TITAN.NS", "TMPV.NS", "TRENT.NS", "ULTRACEMCO.NS",
]

# Shared strategy & risk defaults
MIN_HISTORY_BARS = 60
MIN_SCORE = 5.0
MAX_DIST_SMA20_PCT = 8.0   # Skip entries more than 8% above SMA-20
MAX_DIST_SMA20_ATR = 2.5   # Skip entries more than 2.5x ATR-14 above SMA-20
MAX_RSI_CHASE = 72.0       # Skip heavily overbought entries
ATR_STOP_MULT = 2.0        # Initial stop = Entry - 2.0 x ATR-14
MIN_STOP_PCT = 1.0         # Floor stop distance at 1%
RR_TARGET_MULT = 2.0       # Target = Entry + 2.0 x Risk (1:2 R:R)
DEFAULT_CAPITAL_INR = 100_000.0
DEFAULT_RISK_PCT = 1.0
DEFAULT_MAX_ALLOC_PCT = 25.0

NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json,text/csv,text/html;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": f"{NSE_HOME_URL}/",
}


def create_nse_session(timeout: int = 10) -> requests.Session:
    """Create a requests session warmed with NSE homepage cookies."""
    sess = requests.Session()
    sess.headers.update(NSE_HEADERS)
    try:
        sess.get(NSE_HOME_URL, timeout=timeout)
    except Exception:
        pass
    return sess


def fetch_nifty50_universe(
    sess: requests.Session | None = None,
) -> tuple[list[str], dict[str, str], dict[str, str], str]:
    """Return (tickers, sector_map, company_name_map, source_label)."""
    own_session = sess is None
    client = sess or create_nse_session()
    try:
        resp = client.get(NSE_NIFTY50_CSV_URL, timeout=15)
        resp.raise_for_status()

        df = pd.read_csv(io.StringIO(resp.text))
        df.columns = [c.strip() for c in df.columns]
        symbols_raw = df["Symbol"].dropna().astype(str).str.strip()
        tickers = [f"{sym}.NS" for sym in symbols_raw if sym]
        if len(tickers) < 45:
            raise ValueError(f"Unexpected ticker count ({len(tickers)}) in NSE CSV.")

        sector_map: dict[str, str] = {}
        name_map: dict[str, str] = {}
        for _, row in df.iterrows():
            sym = str(row["Symbol"]).strip()
            if not sym:
                continue
            ticker = f"{sym}.NS"
            if "Industry" in df.columns:
                ind = str(row["Industry"]).strip()
                if ind and ind.lower() != "nan":
                    sector_map[ticker] = ind
            if "Company Name" in df.columns:
                cname = str(row["Company Name"]).strip()
                if cname and cname.lower() != "nan":
                    name_map[ticker] = cname

        return tickers, sector_map, name_map, "NSE live CSV"
    except Exception as exc:
        print(f"NSE CSV fetch failed ({exc}); using Dec 2026 fallback list.")
        return list(NIFTY_50_FALLBACK), {}, {}, "fallback list (Dec 2026)"
    finally:
        if own_session:
            client.close()


def extract_ticker_df(data: pd.DataFrame | None, sym: str) -> pd.DataFrame:
    """Safely extract one ticker's OHLCV frame from a yfinance download result."""
    if data is None or data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        lvl0 = data.columns.get_level_values(0)
        if sym in lvl0:
            return data[sym]
        if data.columns.nlevels > 1:
            lvl1 = data.columns.get_level_values(1)
            if sym in lvl1:
                return data.xs(sym, axis=1, level=1)
        return pd.DataFrame()
    return data


def flatten_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Handle single- vs multi-level OHLCV column layouts."""
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        if "Close" in out.columns.get_level_values(0):
            out.columns = out.columns.get_level_values(0)
        elif "Close" in out.columns.get_level_values(-1):
            out.columns = out.columns.get_level_values(-1)
    return out


def extract_date_index(index: pd.Index) -> list[dt.date]:
    ts_idx = pd.to_datetime(index)
    if ts_idx.tz is not None:
        return list(ts_idx.tz_convert(IST).date)
    return list(ts_idx.date)


def normalize_bar_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Flatten columns, require OHLCV, convert index to sorted IST dates."""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()
    df = flatten_ohlcv(raw_df)
    required = ["Open", "High", "Low", "Close", "Volume"]
    if any(col not in df.columns for col in required):
        return pd.DataFrame()
    df = df[required].dropna(subset=required).copy()
    if df.empty:
        return df
    df.index = extract_date_index(df.index)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.where(loss != 0)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    flat = (gain == 0) & (loss == 0)
    zero_loss = (loss == 0) & (gain > 0)
    return rsi.mask(zero_loss, 100.0).mask(flat, 50.0)


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def compute_indicators(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Add indicators, momentum score, trend flag, and chasing-cap flag."""
    df = normalize_bar_df(raw_df)
    if len(df) < MIN_HISTORY_BARS:
        return pd.DataFrame()

    close = df["Close"]
    vol = df["Volume"]

    df["sma20"] = close.rolling(20).mean()
    df["sma50"] = close.rolling(50).mean()
    df["rsi14"] = compute_rsi(close, 14)
    df["atr14"] = compute_atr(df, 14)
    df["ret_20d_pct"] = ((close / close.shift(20)) - 1.0) * 100.0
    df["avg_vol_20"] = vol.rolling(20).mean()
    df["vol_ratio_5v20"] = vol.rolling(5).mean() / df["avg_vol_20"].replace(0, np.nan)
    df["dist_sma20_pct"] = ((close / df["sma20"]) - 1.0) * 100.0
    df["dist_sma20_atr"] = (close - df["sma20"]) / df["atr14"].replace(0, np.nan)

    df["score"] = (
        (close > df["sma20"]).astype(float) * 2.0
        + (df["sma20"] > df["sma50"]).astype(float) * 2.0
        + ((df["rsi14"] >= 50.0) & (df["rsi14"] <= 70.0)).astype(float) * 2.0
        + (df["vol_ratio_5v20"] >= 1.1).astype(float) * 1.5
        + (df["ret_20d_pct"] / 5.0).clip(lower=-2.0, upper=4.0)
    )

    df["trend_ok"] = (
        (close > df["sma20"])
        & (df["sma20"] > df["sma50"])
        & (df["score"] >= MIN_SCORE)
    )
    df["chasing_ok"] = (
        (df["dist_sma20_pct"] <= MAX_DIST_SMA20_PCT)
        & (df["dist_sma20_atr"] <= MAX_DIST_SMA20_ATR)
        & (df["rsi14"] <= MAX_RSI_CHASE)
    )
    return df


def evaluate_market_regime(index_df: pd.DataFrame) -> dict:
    """Risk-ON only when Nifty 50 (^NSEI) closes strictly above its SMA-50."""
    df = normalize_bar_df(index_df)
    if len(df) < 50:
        return {
            "risk_on": False,
            "reason": f"Insufficient ^NSEI bars ({len(df)}) to compute SMA-50.",
            "as_of": df.index[-1].isoformat() if not df.empty else None,
        }

    sma50 = df["Close"].rolling(50).mean()
    last_close = float(df["Close"].iloc[-1])
    last_sma50 = float(sma50.iloc[-1])
    gap_pct = ((last_close / last_sma50) - 1.0) * 100.0
    risk_on = last_close > last_sma50
    return {
        "risk_on": risk_on,
        "nifty_close": round(last_close, 2),
        "nifty_sma50": round(last_sma50, 2),
        "gap_pct": round(gap_pct, 2),
        "as_of": df.index[-1].isoformat(),
        "reason": (
            f"^NSEI above SMA-50 (+{gap_pct:.2f}%)"
            if risk_on
            else f"^NSEI at or below SMA-50 ({gap_pct:.2f}%) — Cash / No Trade"
        ),
    }


def build_trade_plan(
    entry_price: float,
    atr14: float,
    capital_inr: float = DEFAULT_CAPITAL_INR,
    risk_pct: float = DEFAULT_RISK_PCT,
    max_alloc_pct: float = DEFAULT_MAX_ALLOC_PCT,
) -> dict:
    """Compute ATR stop-loss, 1:2 target, and risk-capped share quantity."""
    risk_per_share = max(atr14 * ATR_STOP_MULT, entry_price * (MIN_STOP_PCT / 100.0))
    stop_loss = max(0.05, entry_price - risk_per_share)
    target_price = entry_price + (risk_per_share * RR_TARGET_MULT)

    risk_budget_inr = capital_inr * (risk_pct / 100.0)
    alloc_cap_inr = capital_inr * (max_alloc_pct / 100.0)

    qty_by_risk = int(risk_budget_inr // risk_per_share) if risk_per_share > 0 else 0
    qty_by_cap = int(alloc_cap_inr // entry_price) if entry_price > 0 else 0
    qty = max(0, min(qty_by_risk, qty_by_cap))

    position_value = qty * entry_price
    planned_risk = qty * risk_per_share

    return {
        "entry_ref_inr": round(entry_price, 2),
        "atr14_inr": round(atr14, 2),
        "stop_loss_inr": round(stop_loss, 2),
        "stop_loss_pct": round(-((entry_price - stop_loss) / entry_price) * 100.0, 2),
        "target_inr": round(target_price, 2),
        "target_pct": round(((target_price - entry_price) / entry_price) * 100.0, 2),
        "risk_reward": f"1:{RR_TARGET_MULT:g}",
        "qty": qty,
        "position_value_inr": round(position_value, 2),
        "max_planned_loss_inr": round(planned_risk, 2),
        "sizing_note": (
            f"Sized for ₹{capital_inr:,.0f} capital ({risk_pct:g}% risk / {max_alloc_pct:g}% cap)"
            if qty > 0
            else f"₹{alloc_cap_inr:,.0f} allocation cap is below 1 share price"
        ),
    }
