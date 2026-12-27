import datetime as dt
import email.utils
import json
import os
import pathlib
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET

import pandas as pd
import requests
import yfinance as yf
from google import genai

from strategy import (
    DEFAULT_CAPITAL_INR,
    DEFAULT_MAX_ALLOC_PCT,
    DEFAULT_RISK_PCT,
    IST,
    build_trade_plan,
    compute_indicators,
    create_nse_session,
    evaluate_market_regime,
    extract_ticker_df,
    fetch_nifty50_universe,
    normalize_bar_df,
)
from tracker import append_picks, append_run_log

HOLIDAY_FILE = pathlib.Path(__file__).with_name("nse_holidays.json")
NSE_EVENT_CALENDAR_URL = "https://www.nseindia.com/api/event-calendar"

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
TELEGRAM_CHUNK_LIMIT = 4000
BATCH_SIZE = 25
MAX_ENRICH_CANDIDATES = 8
NEWS_LOOKBACK_DAYS = 7

ACCOUNT_CAPITAL_INR = float(os.getenv("ACCOUNT_CAPITAL_INR", DEFAULT_CAPITAL_INR))
RISK_PER_TRADE_PCT = float(os.getenv("RISK_PER_TRADE_PCT", DEFAULT_RISK_PCT))
MAX_ALLOC_PCT = float(os.getenv("MAX_ALLOC_PCT", DEFAULT_MAX_ALLOC_PCT))
EARNINGS_WINDOW_DAYS = int(os.getenv("EARNINGS_WINDOW_DAYS", "10"))


def check_holiday_calendar(today_ist: dt.date) -> tuple[bool, str]:
    if today_ist.weekday() >= 5:
        return True, f"Weekend ({today_ist.strftime('%A')})"

    if not HOLIDAY_FILE.exists():
        print(f"Warning: {HOLIDAY_FILE.name} not found; relying on ^NSEI bar check.")
        return False, "Calendar file missing"

    holidays_by_year = json.loads(HOLIDAY_FILE.read_text(encoding="utf-8"))
    year_map = holidays_by_year.get(str(today_ist.year))
    if year_map is None:
        print(
            f"Warning: Year {today_ist.year} missing from {HOLIDAY_FILE.name}. "
            "Relying on ^NSEI bar check."
        )
        return False, f"Year {today_ist.year} missing"

    holiday_name = year_map.get(today_ist.isoformat())
    if holiday_name:
        return True, f"NSE holiday: {holiday_name}"

    return False, "Scheduled trading weekday"


def fetch_nifty_index_6mo() -> pd.DataFrame:
    raw = yf.download(
        "^NSEI",
        period="6mo",
        interval="1d",
        auto_adjust=False,
        progress=False,
    )
    if raw is None or raw.empty:
        return pd.DataFrame()
    return normalize_bar_df(raw)


def fetch_nse_upcoming_results(
    sess: requests.Session,
    symbols: set[str],
    today_ist: dt.date,
    window_days: int,
) -> tuple[dict[str, list[dict]], bool]:
    """Query NSE /api/event-calendar for upcoming Financial Results dates."""
    found: dict[str, list[dict]] = {}
    try:
        resp = sess.get(NSE_EVENT_CALENDAR_URL, timeout=12)
        resp.raise_for_status()
        payload = resp.json()
        rows = payload if isinstance(payload, list) else payload.get("data", [])
        if not isinstance(rows, list):
            return found, False

        cutoff_end = today_ist + dt.timedelta(days=window_days)
        cutoff_start = today_ist - dt.timedelta(days=1)

        for row in rows:
            sym = str(row.get("symbol", "")).strip().upper()
            if sym not in symbols:
                continue
            purpose = f"{row.get('purpose', '')} {row.get('bm_desc', '')}".lower()
            if "result" not in purpose:
                continue
            raw_date = row.get("date") or row.get("bm_date")
            parsed = pd.to_datetime(raw_date, errors="coerce", dayfirst=True)
            if pd.isna(parsed):
                continue
            event_date = parsed.date()
            if cutoff_start <= event_date <= cutoff_end:
                found.setdefault(f"{sym}.NS", []).append(
                    {
                        "date": event_date.isoformat(),
                        "purpose": str(row.get("purpose", "Financial Results")).strip(),
                        "source": "NSE event-calendar",
                    }
                )
        return found, True
    except Exception as exc:
        print(f"NSE event-calendar unavailable ({exc}); will try yfinance fallback.")
        return found, False


def fetch_yf_earnings_within_window(
    ticker: str,
    today_ist: dt.date,
    window_days: int,
) -> tuple[list[dict], bool]:
    """Fallback using Ticker.get_calendar() for upcoming earnings dates."""
    try:
        cal = yf.Ticker(ticker).get_calendar()
        if not isinstance(cal, dict):
            return [], False
        raw_dates = cal.get("Earnings Date")
        if raw_dates is None:
            return [], False
        if not isinstance(raw_dates, (list, tuple)):
            raw_dates = [raw_dates]

        cutoff_end = today_ist + dt.timedelta(days=window_days)
        cutoff_start = today_ist - dt.timedelta(days=1)
        events = []
        for item in raw_dates:
            ts = pd.to_datetime(item, errors="coerce")
            if pd.isna(ts):
                continue
            ev_date = ts.date()
            if cutoff_start <= ev_date <= cutoff_end:
                events.append(
                    {
                        "date": ev_date.isoformat(),
                        "purpose": "Earnings Date (est.)",
                        "source": "yfinance calendar",
                    }
                )
        return events, True
    except Exception as exc:
        print(f"yfinance calendar check failed for {ticker}: {exc}")
        return [], False


def parse_yf_news(ticker: str, now_utc: dt.datetime, max_items: int = 4) -> list[dict]:
    """Read yfinance news (handles nested 'content' and legacy flat dicts)."""
    headlines = []
    cutoff = now_utc - dt.timedelta(days=NEWS_LOOKBACK_DAYS)
    try:
        items = yf.Ticker(ticker).news or []
        for item in items:
            if not isinstance(item, dict):
                continue
            if "content" in item and isinstance(item["content"], dict):
                c = item["content"]
                title = str(c.get("title", "")).strip()
                provider = c.get("provider") or {}
                source = str(provider.get("displayName", "Yahoo Finance")).strip()
                pub_raw = c.get("pubDate") or c.get("displayTime")
                pub_dt = None
                if isinstance(pub_raw, str) and pub_raw:
                    try:
                        pub_dt = dt.datetime.fromisoformat(pub_raw.replace("Z", "+00:00"))
                    except ValueError:
                        pub_dt = None
            else:
                title = str(item.get("title", "")).strip()
                source = str(item.get("publisher", "Yahoo Finance")).strip()
                ts = item.get("providerPublishTime")
                pub_dt = (
                    dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc)
                    if isinstance(ts, (int, float))
                    else None
                )

            if not title:
                continue
            if pub_dt is not None:
                if pub_dt.tzinfo is None:
                    pub_dt = pub_dt.replace(tzinfo=dt.timezone.utc)
                if pub_dt < cutoff:
                    continue
                pub_str = pub_dt.astimezone(IST).strftime("%Y-%m-%d")
            else:
                pub_str = "recent"

            headlines.append({"title": title[:140], "source": source, "date": pub_str})
            if len(headlines) >= max_items:
                break
    except Exception as exc:
        print(f"yfinance news failed for {ticker}: {exc}")
    return headlines


def parse_google_news_rss(
    query_name: str,
    now_utc: dt.datetime,
    max_items: int = 4,
) -> list[dict]:
    """Fallback headline lookup via Google News RSS (India edition)."""
    headlines = []
    cutoff = now_utc - dt.timedelta(days=NEWS_LOOKBACK_DAYS)
    q = urllib.parse.quote_plus(f"{query_name} NSE stock")
    url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10,
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            pub_text = (item.findtext("pubDate") or "").strip()
            src_el = item.find("source")
            source = (
                (src_el.text or "Google News").strip()
                if src_el is not None
                else "Google News"
            )

            pub_str = "recent"
            if pub_text:
                try:
                    pub_dt = email.utils.parsedate_to_datetime(pub_text)
                    if pub_dt.tzinfo is None:
                        pub_dt = pub_dt.replace(tzinfo=dt.timezone.utc)
                    if pub_dt < cutoff:
                        continue
                    pub_str = pub_dt.astimezone(IST).strftime("%Y-%m-%d")
                except Exception:
                    pass

            if not title:
                continue
            headlines.append({"title": title[:140], "source": source, "date": pub_str})
            if len(headlines) >= max_items:
                break
    except Exception as exc:
        print(f"Google News RSS failed for {query_name}: {exc}")
    return headlines


def screen_nifty50(
    tickers: list[str],
    sector_map: dict[str, str],
    name_map: dict[str, str],
) -> tuple[list[dict], dict[str, int]]:
    """Compute indicators across Nifty 50 and apply trend + chasing filters."""
    candidates = []
    stats = {
        "total_valid": 0,
        "failed_trend": 0,
        "failed_chasing": 0,
        "passed_quant": 0,
    }

    for start in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[start : start + BATCH_SIZE]
        if start > 0:
            time.sleep(2)

        data = yf.download(
            batch,
            period="6mo",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            progress=False,
        )
        if data is None or data.empty:
            print(f"Warning: empty batch response for {batch[0]}..{batch[-1]}")
            continue

        for sym in batch:
            try:
                raw_df = extract_ticker_df(data, sym)
                if raw_df.empty:
                    continue
                ind_df = compute_indicators(raw_df)
                if ind_df.empty:
                    continue
                row = ind_df.iloc[-1]
                if pd.isna(row["sma50"]) or pd.isna(row["atr14"]) or pd.isna(row["rsi14"]):
                    continue
                if float(row["avg_vol_20"]) <= 0 or float(row["atr14"]) <= 0:
                    continue

                stats["total_valid"] += 1
                if not bool(row["trend_ok"]):
                    stats["failed_trend"] += 1
                    continue
                if not bool(row["chasing_ok"]):
                    stats["failed_chasing"] += 1
                    continue

                stats["passed_quant"] += 1
                plan = build_trade_plan(
                    entry_price=float(row["Close"]),
                    atr14=float(row["atr14"]),
                    capital_inr=ACCOUNT_CAPITAL_INR,
                    risk_pct=RISK_PER_TRADE_PCT,
                    max_alloc_pct=MAX_ALLOC_PCT,
                )
                entry = {
                    "ticker": sym,
                    "company_name": name_map.get(sym, sym.replace(".NS", "")),
                    "as_of": ind_df.index[-1].isoformat(),
                    "last_close_inr": round(float(row["Close"]), 2),
                    "sma20_inr": round(float(row["sma20"]), 2),
                    "sma50_inr": round(float(row["sma50"]), 2),
                    "dist_sma20_pct": round(float(row["dist_sma20_pct"]), 2),
                    "dist_sma20_atr": round(float(row["dist_sma20_atr"]), 2),
                    "rsi14": round(float(row["rsi14"]), 1),
                    "return_20d_pct": round(float(row["ret_20d_pct"]), 2),
                    "vol_ratio_5v20": round(float(row["vol_ratio_5v20"]), 2),
                    "score": round(float(row["score"]), 2),
                    "trade_plan": plan,
                }
                if sym in sector_map:
                    entry["sector"] = sector_map[sym]
                candidates.append(entry)
            except Exception as exc:
                print(f"Skipping {sym}: {exc}")
                continue

    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates[:MAX_ENRICH_CANDIDATES], stats


def enrich_with_events_and_news(
    candidates: list[dict],
    sess: requests.Session,
    today_ist: dt.date,
) -> tuple[list[dict], list[str]]:
    """Filter out near-term quarterly results and attach recent headlines."""
    now_utc = dt.datetime.now(dt.timezone.utc)
    bare_symbols = {c["ticker"].replace(".NS", "").upper() for c in candidates}
    nse_events, nse_ok = fetch_nse_upcoming_results(
        sess, bare_symbols, today_ist, EARNINGS_WINDOW_DAYS
    )

    clean = []
    skipped_earnings = []
    for c in candidates:
        sym = c["ticker"]
        events = nse_events.get(sym, [])
        calendar_confirmed = nse_ok

        if not events:
            yf_events, yf_ok = fetch_yf_earnings_within_window(
                sym, today_ist, EARNINGS_WINDOW_DAYS
            )
            if yf_events:
                events = yf_events
                calendar_confirmed = True
            else:
                calendar_confirmed = calendar_confirmed or yf_ok

        if events:
            ev_desc = f"{sym} ({events[0]['date']} - {events[0]['source']})"
            skipped_earnings.append(ev_desc)
            continue

        c["results_status"] = (
            f"No results flagged in next {EARNINGS_WINDOW_DAYS}d"
            if calendar_confirmed
            else "Unconfirmed (verify on NSE before buying)"
        )

        headlines = parse_yf_news(sym, now_utc, max_items=4)
        if len(headlines) < 2:
            rss_hits = parse_google_news_rss(c["company_name"], now_utc, max_items=4)
            seen_titles = {h["title"].lower() for h in headlines}
            for h in rss_hits:
                if h["title"].lower() not in seen_titles:
                    headlines.append(h)
                    seen_titles.add(h["title"].lower())
                if len(headlines) >= 4:
                    break
        c["recent_headlines"] = headlines
        clean.append(c)

        if len(clean) >= 5:
            break
        time.sleep(0.3)

    return clean, skipped_earnings


def pick_top_two_with_gemini(clean_candidates: list[dict], today_ist: dt.date) -> dict:
    """Ask Gemini to select up to 2 tickers and write concise commentary."""
    fallback = {
        "picks": [
            {
                "ticker": c["ticker"],
                "why": (
                    f"Score {c['score']}, 20d {c['return_20d_pct']:+.2f}%, "
                    f"RSI {c['rsi14']}, vol ratio {c['vol_ratio_5v20']}x."
                ),
                "catalyst_or_news": (
                    f"{len(c['recent_headlines'])} recent headline(s) fetched; review manually."
                    if c["recent_headlines"]
                    else "No recent headlines returned."
                ),
                "main_risk": "Verify live price, corporate filings, and results date before entry.",
            }
            for c in clean_candidates[:2]
        ],
        "source": "quant-fallback",
    }

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return fallback

    slim = [
        {
            "ticker": c["ticker"],
            "sector": c.get("sector", "N/A"),
            "score": c["score"],
            "return_20d_pct": c["return_20d_pct"],
            "rsi14": c["rsi14"],
            "dist_sma20_pct": c["dist_sma20_pct"],
            "vol_ratio_5v20": c["vol_ratio_5v20"],
            "results_status": c["results_status"],
            "recent_headlines": c["recent_headlines"],
        }
        for c in clean_candidates
    ]

    prompt = f"""Date (IST): {today_ist.isoformat()}
Select the best 2 short-term momentum setups (or fewer if headlines show severe red flags on others) from these pre-filtered Nifty 50 candidates.
Rules:
- Use ONLY the data and headlines supplied below. Do NOT invent prices, stop-losses, news, or results dates.
- If a candidate has negative headlines (downgrade, regulatory fine, fraud probe, weak guidance, block sale), penalize it and mention that risk.
- If recent_headlines is empty, say "No recent headlines returned" (never say "no negative news").
- Return VALID JSON ONLY (no markdown prose outside JSON) matching this schema:
{{
  "picks": [
    {{
      "ticker": "EXACT_TICKER_FROM_LIST",
      "why": "1-2 concise sentences using the metrics",
      "catalyst_or_news": "1 concise sentence summarizing headlines or noting none returned",
      "main_risk": "1 concise sentence on downside/extension/event risk"
    }}
  ]
}}

Candidates:
{json.dumps(slim, indent=2)}
"""
    try:
        client = genai.Client(api_key=api_key)
        interaction = client.interactions.create(model=GEMINI_MODEL, input=prompt)
        raw_text = (interaction.output_text or "").strip()
        cleaned = re.sub(
            r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.IGNORECASE
        ).strip()
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            return fallback

        valid_tickers = {c["ticker"] for c in clean_candidates}
        verified_picks = []
        seen = set()
        for p in parsed.get("picks", []):
            if not isinstance(p, dict):
                continue
            sym = str(p.get("ticker", "")).strip()
            if sym in valid_tickers and sym not in seen:
                verified_picks.append(
                    {
                        "ticker": sym,
                        "why": str(p.get("why", "")).strip(),
                        "catalyst_or_news": str(p.get("catalyst_or_news", "")).strip(),
                        "main_risk": str(p.get("main_risk", "")).strip(),
                    }
                )
                seen.add(sym)
            if len(verified_picks) == 2:
                break
        if not verified_picks:
            return fallback
        return {"picks": verified_picks, "source": GEMINI_MODEL}
    except Exception as exc:
        print(f"Gemini selection failed ({exc}); using quantitative top-2 fallback.")
        return fallback


def format_telegram_report(
    today_ist: dt.date,
    regime: dict,
    universe_source: str,
    stats: dict[str, int],
    skipped_earnings: list[str],
    clean_candidates: list[dict],
    ai_result: dict,
) -> str:
    by_ticker = {c["ticker"]: c for c in clean_candidates}
    latest_bar = max(c["as_of"] for c in clean_candidates)
    lines = [
        "Nifty 50 V2 Momentum Screener",
        f"Run: {today_ist.isoformat()} (IST) | Bar: {latest_bar}",
        f"Regime: RISK-ON ({regime['nifty_close']} vs SMA50 {regime['nifty_sma50']}, {regime['gap_pct']:+.2f}%)",
        f"Universe: {universe_source} | Valid: {stats['total_valid']} | Quant passed: {stats['passed_quant']}",
        f"Filtered out: {stats['failed_trend']} trend, {stats['failed_chasing']} chasing cap",
    ]
    if skipped_earnings:
        lines.append(
            f"Skipped (results in {EARNINGS_WINDOW_DAYS}d): {', '.join(skipped_earnings)}"
        )

    lines.append("")
    lines.append(f"Top {len(ai_result['picks'])} Setups (analysis: {ai_result['source']}):")

    for idx, pick in enumerate(ai_result["picks"], start=1):
        c = by_ticker[pick["ticker"]]
        tp = c["trade_plan"]
        sector_txt = f" ({c['sector']})" if "sector" in c else ""
        lines.extend(
            [
                "",
                f"{idx}. {c['ticker']}{sector_txt} | Score: {c['score']}",
                f"Close: ₹{tp['entry_ref_inr']:,.2f} | SMA20: ₹{c['sma20_inr']:,.2f} ({c['dist_sma20_pct']:+.2f}%, {c['dist_sma20_atr']:.2f} ATR)",
                f"RSI14: {c['rsi14']} | 20d: {c['return_20d_pct']:+.2f}% | Vol: {c['vol_ratio_5v20']}x",
                f"Stop-loss: ₹{tp['stop_loss_inr']:,.2f} ({tp['stop_loss_pct']}%) | Target ({tp['risk_reward']}): ₹{tp['target_inr']:,.2f} (+{tp['target_pct']}%)",
                f"Qty: {tp['qty']} sh (₹{tp['position_value_inr']:,.0f}, max risk ₹{tp['max_planned_loss_inr']:,.0f})",
                f"Sizing basis: {tp['sizing_note']}",
                f"Results: {c['results_status']}",
                f"Why: {pick['why']}",
                f"News: {pick['catalyst_or_news']}",
                f"Risk: {pick['main_risk']}",
            ]
        )

    lines.extend(
        [
            "",
            "Reminder: Automated screening output only (not SEBI-registered advice or guaranteed returns). Check live broker charts, corporate filings, and results dates before placing any order.",
        ]
    )
    return "\n".join(lines)


def send_telegram(text: str) -> None:
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    url = f"https://api.telegram.org/bot{token}/sendMessage"

    remaining = text.strip()
    while remaining:
        if len(remaining) <= TELEGRAM_CHUNK_LIMIT:
            chunk, remaining = remaining, ""
        else:
            split_at = remaining.rfind("\n", 0, TELEGRAM_CHUNK_LIMIT)
            if split_at <= 0:
                split_at = TELEGRAM_CHUNK_LIMIT
            chunk = remaining[:split_at].strip()
            remaining = remaining[split_at:].strip()

        resp = requests.post(
            url,
            json={
                "chat_id": chat_id,
                "text": chunk,
                "disable_web_page_preview": True,
            },
            timeout=20,
        )
        resp.raise_for_status()


def main() -> None:
    today_ist = dt.datetime.now(IST).date()
    force_run = os.getenv("FORCE_RUN", "false").lower() == "true"

    if not force_run:
        skip, reason = check_holiday_calendar(today_ist)
        if skip:
            print(f"Skipping screener for {today_ist.isoformat()} IST — {reason}.")
            return

    try:
        nifty_df = fetch_nifty_index_6mo()
        if nifty_df.empty:
            raise RuntimeError(
                "No ^NSEI data returned (Yahoo Finance rate limit or outage)."
            )

        latest_idx_date = nifty_df.index[-1]
        if not force_run and latest_idx_date != today_ist:
            print(
                f"Latest ^NSEI bar is {latest_idx_date}, expected {today_ist}. "
                "Skipping Telegram alert (unscheduled closure or stale feed)."
            )
            return

        regime = evaluate_market_regime(nifty_df)
        if not regime["risk_on"]:
            msg_lines = [
                "Nifty 50 V2 Momentum Screener",
                f"Run: {today_ist.isoformat()} (IST) | Bar: {regime.get('as_of', 'N/A')}",
                "Regime: RISK-OFF — No Trade / Cash Today",
                f"Reason: {regime['reason']}",
            ]
            if "nifty_close" in regime:
                msg_lines.append(
                    f"^NSEI Close: {regime['nifty_close']} | SMA-50: {regime['nifty_sma50']}"
                )
            msg_lines.extend(
                [
                    "",
                    "Bot skipped buy picks deliberately to avoid weak-market breakouts.",
                ]
            )
            send_telegram("\n".join(msg_lines))
            if not force_run:
                append_run_log(
                    run_date=today_ist,
                    bar_date=str(regime.get("as_of", "")),
                    regime="RISK-OFF",
                    nifty_close=regime.get("nifty_close", ""),
                    status="NO_TRADE_REGIME",
                    picks_count=0,
                )
            print("Sent RISK-OFF No-Trade alert.")
            return

        with create_nse_session() as sess:
            tickers, sector_map, name_map, universe_source = fetch_nifty50_universe(sess)
            top_quant, stats = screen_nifty50(tickers, sector_map, name_map)

            if stats["total_valid"] == 0:
                raise RuntimeError(
                    "No valid Nifty 50 data returned (possible Yahoo rate limit)."
                )

            if not top_quant:
                msg = "\n".join(
                    [
                        "Nifty 50 V2 Momentum Screener",
                        f"Run: {today_ist.isoformat()} (IST) | Bar: {regime['as_of']}",
                        f"Regime: RISK-ON ({regime['nifty_close']} vs SMA50 {regime['nifty_sma50']})",
                        "Result: No Trade — 0 stocks passed trend + chasing filters.",
                        f"Valid: {stats['total_valid']} | Failed trend: {stats['failed_trend']} | Failed chasing cap: {stats['failed_chasing']}",
                    ]
                )
                send_telegram(msg)
                if not force_run:
                    append_run_log(
                        run_date=today_ist,
                        bar_date=str(regime["as_of"]),
                        regime="RISK-ON",
                        nifty_close=regime["nifty_close"],
                        status="NO_QUALIFIERS",
                        picks_count=0,
                    )
                print("Sent 0-qualifiers alert.")
                return

            clean_candidates, skipped_earnings = enrich_with_events_and_news(
                top_quant, sess, today_ist
            )

        if not clean_candidates:
            msg = "\n".join(
                [
                    "Nifty 50 V2 Momentum Screener",
                    f"Run: {today_ist.isoformat()} (IST) | Bar: {regime['as_of']}",
                    "Result: No Trade — all top candidates had upcoming results.",
                    f"Skipped: {', '.join(skipped_earnings)}",
                ]
            )
            send_telegram(msg)
            if not force_run:
                append_run_log(
                    run_date=today_ist,
                    bar_date=str(regime["as_of"]),
                    regime="RISK-ON",
                    nifty_close=regime["nifty_close"],
                    status="ALL_SKIPPED_EARNINGS",
                    picks_count=0,
                    skipped_earnings=skipped_earnings,
                )
            print("Sent all-skipped-for-earnings alert.")
            return

        ai_result = pick_top_two_with_gemini(clean_candidates, today_ist)
        report = format_telegram_report(
            today_ist=today_ist,
            regime=regime,
            universe_source=universe_source,
            stats=stats,
            skipped_earnings=skipped_earnings,
            clean_candidates=clean_candidates,
            ai_result=ai_result,
        )
        send_telegram(report)

        if not force_run:
            by_ticker = {c["ticker"]: c for c in clean_candidates}
            picked_items = [by_ticker[p["ticker"]] for p in ai_result["picks"]]
            added = append_picks(
                run_date=today_ist,
                selected_candidates=picked_items,
                ai_source=ai_result["source"],
            )
            append_run_log(
                run_date=today_ist,
                bar_date=str(regime["as_of"]),
                regime="RISK-ON",
                nifty_close=regime["nifty_close"],
                status="PICKS_SENT",
                picks_count=len(picked_items),
                skipped_earnings=skipped_earnings,
            )
            print(f"Logged {added} new pick(s) to data/picks_log.csv.")
        else:
            print("FORCE_RUN=true: skipped CSV logging to keep history clean.")

        print(f"Sent V2 Nifty 50 Telegram summary ({len(ai_result['picks'])} picks).")
    except Exception as exc:
        error_msg = f"Nifty 50 V2 screener failed ({today_ist.isoformat()} IST): {exc}"
        print(error_msg)
        try:
            send_telegram(error_msg)
        except Exception as tg_exc:
            print(f"Also failed to notify Telegram: {tg_exc}")
        raise


if __name__ == "__main__":
    main()
