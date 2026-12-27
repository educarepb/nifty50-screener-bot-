import argparse
import datetime as dt
import json
import os
import pathlib
import time

import pandas as pd
import requests
import yfinance as yf

from strategy import IST, extract_ticker_df, normalize_bar_df
from tracker import (
    PICKS_CSV,
    PICK_COLUMNS,
    RUNS_CSV,
    delivery_leg_charges,
    read_csv_rows,
    write_csv_rows,
)

HOLIDAY_FILE = pathlib.Path(__file__).with_name("nse_holidays.json")
TELEGRAM_CHUNK_LIMIT = 4000
BATCH_SIZE = 25


def _to_float(val: str | float | None) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _to_int(val: str | int | None, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return int(float(val))
    except ValueError:
        return default


def download_bars(
    tickers: list[str],
    start_date: dt.date,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    start_str = (start_date - dt.timedelta(days=5)).isoformat()
    idx_raw = yf.download(
        "^NSEI",
        start=start_str,
        interval="1d",
        auto_adjust=False,
        progress=False,
    )
    nifty_df = (
        normalize_bar_df(idx_raw)
        if idx_raw is not None and not idx_raw.empty
        else pd.DataFrame()
    )

    stock_dfs: dict[str, pd.DataFrame] = {}
    unique_tickers = sorted(set(tickers))
    for start in range(0, len(unique_tickers), BATCH_SIZE):
        batch = unique_tickers[start : start + BATCH_SIZE]
        if start > 0:
            time.sleep(2)
        data = yf.download(
            batch,
            start=start_str,
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            progress=False,
        )
        if data is None or data.empty:
            continue
        for sym in batch:
            raw = extract_ticker_df(data, sym)
            df = normalize_bar_df(raw)
            if not df.empty:
                stock_dfs[sym] = df

    return nifty_df, stock_dfs


def calc_nifty_return_pct(
    nifty_df: pd.DataFrame,
    entry_date: dt.date,
    exit_date: dt.date,
) -> str:
    if nifty_df.empty:
        return ""
    entry_slice = nifty_df.loc[entry_date:]
    exit_slice = nifty_df.loc[:exit_date]
    if entry_slice.empty or exit_slice.empty:
        return ""
    entry_open = float(entry_slice.iloc[0]["Open"])
    exit_close = float(exit_slice.iloc[-1]["Close"])
    if entry_open <= 0:
        return ""
    return f"{((exit_close / entry_open) - 1.0) * 100.0:.2f}"


def evaluate_picks(
    rows: list[dict[str, str]],
    max_hold_days: int,
    brokerage: float,
    slippage_bps: float,
    dp_charge_sell: float,
) -> tuple[list[dict[str, str]], str, int]:
    """Update PENDING_ENTRY and OPEN rows in place; leave CLOSED rows frozen."""
    active = [r for r in rows if r.get("status") in ("PENDING_ENTRY", "OPEN")]
    if not active:
        idx_raw = yf.download(
            "^NSEI", period="1mo", interval="1d", auto_adjust=False, progress=False
        )
        nifty_df = (
            normalize_bar_df(idx_raw)
            if idx_raw is not None and not idx_raw.empty
            else pd.DataFrame()
        )
        latest_bar = nifty_df.index[-1].isoformat() if not nifty_df.empty else "N/A"
        return rows, latest_bar, 0

    min_signal = min(dt.date.fromisoformat(r["signal_date"]) for r in active)
    tickers = [r["ticker"] for r in active]
    nifty_df, stock_dfs = download_bars(tickers, min_signal)
    latest_bar = nifty_df.index[-1].isoformat() if not nifty_df.empty else "N/A"
    slip = slippage_bps / 10_000.0
    updated_count = 0

    for r in rows:
        if r.get("status") not in ("PENDING_ENTRY", "OPEN"):
            continue

        sdf = stock_dfs.get(r["ticker"])
        if sdf is None or sdf.empty:
            continue

        sig_date = dt.date.fromisoformat(r["signal_date"])
        future_bars = sdf.loc[sdf.index > sig_date]
        if future_bars.empty:
            continue

        planned_stop = _to_float(r.get("planned_stop_inr"))
        planned_target = _to_float(r.get("planned_target_inr"))
        if planned_stop is None or planned_target is None:
            continue

        entry_date = future_bars.index[0]
        entry_open = float(future_bars.iloc[0]["Open"])
        if entry_open <= 0:
            continue

        # Skip unrealistic fills when next open gaps past planned stop or target
        if entry_open <= planned_stop or entry_open >= planned_target:
            r["status"] = "SKIPPED_GAP"
            r["entry_date"] = entry_date.isoformat()
            r["entry_price_inr"] = f"{entry_open:.2f}"
            r["exit_date"] = entry_date.isoformat()
            r["exit_price_inr"] = ""
            r["exit_reason"] = (
                "SKIPPED_GAP_DOWN" if entry_open <= planned_stop else "SKIPPED_GAP_UP"
            )
            r["hold_days"] = "0"
            r["gross_return_pct"] = ""
            r["charges_inr"] = ""
            r["net_pnl_inr"] = ""
            r["net_return_pct"] = ""
            r["nifty_return_pct"] = ""
            updated_count += 1
            continue

        entry_fill = entry_open * (1.0 + slip)
        qty = _to_int(r.get("qty"), 0)
        buy_val = qty * entry_fill
        buy_chg = (
            delivery_leg_charges(buy_val, "BUY", brokerage, dp_charge_sell)
            if qty > 0
            else 0.0
        )

        exit_date = future_bars.index[-1]
        exit_fill = float(future_bars.iloc[-1]["Close"])
        exit_reason = "OPEN_MTM"
        final_status = "OPEN"
        hold_days = 0

        for idx_pos, (b_date, bar) in enumerate(future_bars.iterrows()):
            hold_days = idx_pos + 1
            o_px = float(bar["Open"])
            l_px = float(bar["Low"])
            h_px = float(bar["High"])
            c_px = float(bar["Close"])

            if idx_pos > 0 and o_px <= planned_stop:
                exit_date = b_date
                exit_fill = o_px * (1.0 - slip)
                exit_reason = "STOP_GAP"
                final_status = "CLOSED"
                break
            if l_px <= planned_stop:
                exit_date = b_date
                exit_fill = planned_stop * (1.0 - slip)
                exit_reason = "STOP"
                final_status = "CLOSED"
                break
            if h_px >= planned_target:
                exit_date = b_date
                exit_fill = planned_target * (1.0 - slip)
                exit_reason = "TARGET"
                final_status = "CLOSED"
                break
            if hold_days >= max_hold_days:
                exit_date = b_date
                exit_fill = c_px * (1.0 - slip)
                exit_reason = "MAX_HOLD"
                final_status = "CLOSED"
                break

        gross_pct = ((exit_fill / entry_fill) - 1.0) * 100.0
        r["status"] = final_status
        r["entry_date"] = entry_date.isoformat()
        r["entry_price_inr"] = f"{entry_fill:.2f}"
        r["exit_date"] = exit_date.isoformat()
        r["exit_price_inr"] = f"{exit_fill:.2f}"
        r["exit_reason"] = exit_reason
        r["hold_days"] = str(hold_days)
        r["gross_return_pct"] = f"{gross_pct:.2f}"

        if qty > 0:
            sell_val = qty * exit_fill
            sell_chg = delivery_leg_charges(sell_val, "SELL", brokerage, dp_charge_sell)
            total_chg = buy_chg + sell_chg
            net_pnl = (sell_val - sell_chg) - (buy_val + buy_chg)
            net_pct = (net_pnl / (buy_val + buy_chg)) * 100.0
            r["charges_inr"] = f"{total_chg:.2f}"
            r["net_pnl_inr"] = f"{net_pnl:.2f}"
            r["net_return_pct"] = f"{net_pct:.2f}"
        else:
            r["charges_inr"] = ""
            r["net_pnl_inr"] = ""
            r["net_return_pct"] = ""

        r["nifty_return_pct"] = calc_nifty_return_pct(nifty_df, entry_date, exit_date)
        updated_count += 1

    return rows, latest_bar, updated_count


def count_week_holidays(week_start: dt.date, week_end: dt.date) -> int:
    if not HOLIDAY_FILE.exists():
        return 0
    holidays_by_year = json.loads(HOLIDAY_FILE.read_text(encoding="utf-8"))
    count = 0
    cursor = week_start
    cap = min(week_end, week_start + dt.timedelta(days=4))
    while cursor <= cap:
        year_map = holidays_by_year.get(str(cursor.year), {})
        if cursor.isoformat() in year_map:
            count += 1
        cursor += dt.timedelta(days=1)
    return count


def _trade_return_for_winrate(r: dict[str, str]) -> float | None:
    net = _to_float(r.get("net_return_pct"))
    if net is not None:
        return net
    return _to_float(r.get("gross_return_pct"))


def summarize_closed(closed: list[dict[str, str]]) -> dict:
    returns = []
    wins = []
    losses = []
    nifty_rets = []
    hold_days = []
    exit_counts: dict[str, int] = {}
    total_net_pnl = 0.0
    total_charges = 0.0
    gross_win_inr = 0.0
    gross_loss_inr = 0.0
    sized_count = 0

    for r in closed:
        ret = _trade_return_for_winrate(r)
        if ret is not None:
            returns.append(ret)
            if ret > 0:
                wins.append(ret)
            else:
                losses.append(ret)

        nr = _to_float(r.get("nifty_return_pct"))
        if nr is not None and ret is not None:
            nifty_rets.append(nr)

        hold_days.append(_to_int(r.get("hold_days"), 0))
        reason = r.get("exit_reason", "OTHER")
        exit_counts[reason] = exit_counts.get(reason, 0) + 1

        pnl = _to_float(r.get("net_pnl_inr"))
        chg = _to_float(r.get("charges_inr"))
        if pnl is not None:
            sized_count += 1
            total_net_pnl += pnl
            if pnl > 0:
                gross_win_inr += pnl
            else:
                gross_loss_inr += pnl
        if chg is not None:
            total_charges += chg

    n = len(returns)
    win_rate = (len(wins) / n * 100.0) if n > 0 else 0.0
    avg_win = (sum(wins) / len(wins)) if wins else 0.0
    avg_loss = (sum(losses) / len(losses)) if losses else 0.0
    avg_ret = (sum(returns) / n) if n > 0 else 0.0
    avg_nifty = (sum(nifty_rets) / len(nifty_rets)) if nifty_rets else 0.0
    avg_hold = (sum(hold_days) / len(hold_days)) if hold_days else 0.0

    if gross_loss_inr < 0:
        pf = f"{gross_win_inr / abs(gross_loss_inr):.2f}"
    elif gross_win_inr > 0:
        pf = "inf"
    else:
        pf = "N/A"

    return {
        "count": len(closed),
        "sized_count": sized_count,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "avg_ret": avg_ret,
        "avg_nifty": avg_nifty,
        "has_nifty": bool(nifty_rets),
        "avg_hold": avg_hold,
        "total_net_pnl": total_net_pnl,
        "total_charges": total_charges,
        "pf": pf,
        "exit_counts": exit_counts,
    }


def build_scorecards(
    rows: list[dict[str, str]],
    runs: list[dict[str, str]],
    today_ist: dt.date,
    latest_bar: str,
    max_hold_days: int,
) -> tuple[str, str]:
    week_start = today_ist - dt.timedelta(days=today_ist.weekday())
    week_runs = [
        r for r in runs
        if week_start.isoformat() <= r.get("run_date", "") <= today_ist.isoformat()
    ]
    week_picks = [
        r for r in rows
        if week_start.isoformat() <= r.get("signal_date", "") <= today_ist.isoformat()
    ]
    risk_on_days = sum(1 for r in week_runs if r.get("regime") == "RISK-ON")
    risk_off_days = sum(1 for r in week_runs if r.get("regime") == "RISK-OFF")
    holidays_this_week = count_week_holidays(week_start, today_ist)

    closed = [r for r in rows if r.get("status") == "CLOSED"]
    open_pos = [r for r in rows if r.get("status") == "OPEN"]
    pending = [r for r in rows if r.get("status") == "PENDING_ENTRY"]
    skipped = [r for r in rows if r.get("status") == "SKIPPED_GAP"]

    cutoff_30d = (today_ist - dt.timedelta(days=30)).isoformat()
    closed_30d = [r for r in closed if r.get("exit_date", "") >= cutoff_30d]

    all_stats = summarize_closed(closed)
    r30_stats = summarize_closed(closed_30d)

    tg = [
        "Nifty 50 Weekly Win-Rate Scorecard",
        f"Week: {week_start.isoformat()} to {today_ist.isoformat()} (IST) | Latest bar: {latest_bar}",
        f"This week runs: {risk_on_days} RISK-ON, {risk_off_days} RISK-OFF, {holidays_this_week} NSE holiday(s) | New picks: {len(week_picks)}",
        "",
    ]

    if not rows:
        tg.append("No picks logged yet in data/picks_log.csv.")
        tg.append(
            "Once RISK-ON picks are sent and evaluated at next-day Open, win-rate stats will appear here."
        )
    else:
        tg.append("Closed Trades (All-Time):")
        if all_stats["count"] == 0:
            tg.append(
                "No closed trades yet (active picks are still open or pending next-day entry)."
            )
        else:
            ec = all_stats["exit_counts"]
            exits_str = (
                f"Target {ec.get('TARGET', 0)}, Stop {ec.get('STOP', 0)}, "
                f"Stop-Gap {ec.get('STOP_GAP', 0)}, MaxHold {ec.get('MAX_HOLD', 0)}"
            )
            tg.extend(
                [
                    f"Trades: {all_stats['count']} ({all_stats['wins']}W / {all_stats['losses']}L) | Win Rate: {all_stats['win_rate']:.1f}%",
                    f"Avg Win: {all_stats['avg_win']:+.2f}% | Avg Loss: {all_stats['avg_loss']:+.2f}% | Profit Factor: {all_stats['pf']}",
                    f"Avg Trade Return: {all_stats['avg_ret']:+.2f}% | Avg Hold: {all_stats['avg_hold']:.1f}d",
                ]
            )
            if all_stats["has_nifty"]:
                alpha = all_stats["avg_ret"] - all_stats["avg_nifty"]
                tg.append(
                    f"Benchmark (^NSEI same window): {all_stats['avg_nifty']:+.2f}% | Alpha: {alpha:+.2f}%"
                )
            if all_stats["sized_count"] > 0:
                tg.append(
                    f"Net P&L ({all_stats['sized_count']} sized): ₹{all_stats['total_net_pnl']:+,.2f} | Charges: ₹{all_stats['total_charges']:,.2f}"
                )
            tg.append(f"Exits: {exits_str}")

            if r30_stats["count"] > 0:
                tg.append(
                    f"Last 30d closed: {r30_stats['count']} trades ({r30_stats['wins']}W/{r30_stats['losses']}L), "
                    f"Win Rate {r30_stats['win_rate']:.1f}%, Avg {r30_stats['avg_ret']:+.2f}%"
                )

            if all_stats["count"] < 20:
                tg.append(
                    f"Sample note: Only {all_stats['count']} closed trade(s) so far — fewer than 20 is too small to judge true accuracy."
                )

        tg.append("")
        tg.append(f"Open Positions ({len(open_pos)}, mark-to-market):")
        if not open_pos:
            tg.append("None")
        else:
            for r in open_pos:
                ret_disp = (
                    r["net_return_pct"]
                    if r.get("net_return_pct")
                    else r.get("gross_return_pct", "0")
                )
                tag = " [0 sh gross]" if _to_int(r.get("qty"), 0) == 0 else " net"
                tg.append(
                    f"- {r['ticker']} (in {r['entry_date']}, d{r['hold_days']}/{max_hold_days}): "
                    f"₹{r['entry_price_inr']} to ₹{r['exit_price_inr']} ({_to_float(ret_disp) or 0:+.2f}%{tag}) | "
                    f"SL ₹{r['planned_stop_inr']} / T ₹{r['planned_target_inr']}"
                )

        if pending or skipped:
            tg.append("")
            tg.append(
                f"Pending next-open entry: {len(pending)} | Skipped (gapped past SL/Target): {len(skipped)}"
            )

    tg.extend(
        [
            "",
            "Method: Next-day Open fill + slippage, FY 2026-27 NSE delivery charges. Automated tracking only, not SEBI-registered advice.",
        ]
    )

    md = [
        f"## Nifty 50 Weekly Scorecard ({week_start} to {today_ist})",
        "",
        f"- **Latest NSE bar:** `{latest_bar}`",
        f"- **Runs this week:** `{risk_on_days}` RISK-ON, `{risk_off_days}` RISK-OFF, `{holidays_this_week}` holiday(s) | **New picks:** `{len(week_picks)}`",
        f"- **Closed (all-time):** `{all_stats['count']}` (`{all_stats['wins']}W / {all_stats['losses']}L`), Win Rate **`{all_stats['win_rate']:.1f}%`**, Profit Factor **`{all_stats['pf']}`**",
        (
            f"- **Avg return vs ^NSEI:** `{all_stats['avg_ret']:+.2f}%` vs `{all_stats['avg_nifty']:+.2f}%`"
            if all_stats["has_nifty"]
            else f"- **Avg return:** `{all_stats['avg_ret']:+.2f}%`"
        ),
        f"- **Net P&L / Charges:** `₹{all_stats['total_net_pnl']:+,.2f}` / `₹{all_stats['total_charges']:,.2f}`",
        f"- **Active queue:** `{len(open_pos)}` open, `{len(pending)}` pending entry, `{len(skipped)}` skipped gap",
    ]
    if open_pos:
        md.extend(
            [
                "",
                "| Ticker | Entry Date | Entry ₹ | Latest ₹ | Return % | Hold | Stop ₹ | Target ₹ |",
                "| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: |",
            ]
        )
        for r in open_pos:
            ret_disp = (
                r["net_return_pct"]
                if r.get("net_return_pct")
                else r.get("gross_return_pct", "")
            )
            md.append(
                f"| {r['ticker']} | {r['entry_date']} | ₹{r['entry_price_inr']} | ₹{r['exit_price_inr']} | "
                f"{ret_disp}% | {r['hold_days']}/{max_hold_days} | ₹{r['planned_stop_inr']} | ₹{r['planned_target_inr']} |"
            )

    return "\n".join(tg), "\n".join(md)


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
    parser = argparse.ArgumentParser(
        description="Update Nifty 50 pick outcomes and send Friday scorecard."
    )
    parser.add_argument(
        "--max-hold", type=int, default=int(os.getenv("MAX_HOLD_DAYS", "20"))
    )
    parser.add_argument(
        "--brokerage",
        type=float,
        default=float(os.getenv("BROKERAGE_PER_ORDER", "0.0")),
    )
    parser.add_argument(
        "--slippage-bps", type=float, default=float(os.getenv("SLIPPAGE_BPS", "5.0"))
    )
    parser.add_argument(
        "--dp-charge",
        type=float,
        default=float(os.getenv("DP_CHARGE_SELL", "15.34")),
    )
    parser.add_argument("--summary-md", default="")
    parser.add_argument("--no-telegram", action="store_true")
    args = parser.parse_args()

    today_ist = dt.datetime.now(IST).date()
    rows = read_csv_rows(PICKS_CSV)
    runs = read_csv_rows(RUNS_CSV)

    rows, latest_bar, updated_count = evaluate_picks(
        rows=rows,
        max_hold_days=args.max_hold,
        brokerage=args.brokerage,
        slippage_bps=args.slippage_bps,
        dp_charge_sell=args.dp_charge,
    )

    if updated_count > 0 or not PICKS_CSV.exists():
        write_csv_rows(PICKS_CSV, PICK_COLUMNS, rows)
        print(f"Updated {updated_count} pick row(s) in {PICKS_CSV}.")
    else:
        print("No pick outcome updates needed.")

    tg_text, md_text = build_scorecards(
        rows=rows,
        runs=runs,
        today_ist=today_ist,
        latest_bar=latest_bar,
        max_hold_days=args.max_hold,
    )
    print("\n" + tg_text + "\n")

    if args.summary_md:
        pathlib.Path(args.summary_md).write_text(md_text, encoding="utf-8")

    if not args.no_telegram:
        send_telegram(tg_text)
        print("Sent Friday scorecard to Telegram.")


if __name__ == "__main__":
    main()
