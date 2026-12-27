import argparse
import datetime as dt
import pathlib
import time

import pandas as pd
import yfinance as yf

from strategy import (
    DEFAULT_CAPITAL_INR,
    DEFAULT_MAX_ALLOC_PCT,
    DEFAULT_RISK_PCT,
    build_trade_plan,
    compute_indicators,
    extract_ticker_df,
    fetch_nifty50_universe,
    normalize_bar_df,
)
from tracker import delivery_leg_charges

BATCH_SIZE = 25


def download_history(
    tickers: list[str],
    period: str,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    idx_raw = yf.download(
        "^NSEI", period=period, interval="1d", auto_adjust=False, progress=False
    )
    nifty_df = normalize_bar_df(idx_raw)
    if nifty_df.empty:
        raise RuntimeError("Failed to download ^NSEI history.")
    nifty_df["sma50"] = nifty_df["Close"].rolling(50).mean()

    stock_dfs: dict[str, pd.DataFrame] = {}
    for start in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[start : start + BATCH_SIZE]
        if start > 0:
            time.sleep(2)
        data = yf.download(
            batch,
            period=period,
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            progress=False,
        )
        if data is None or data.empty:
            continue
        for sym in batch:
            raw = extract_ticker_df(data, sym)
            ind = compute_indicators(raw)
            if not ind.empty:
                stock_dfs[sym] = ind

    return nifty_df, stock_dfs


def run_simulation(
    label: str,
    nifty_df: pd.DataFrame,
    stock_dfs: dict[str, pd.DataFrame],
    use_regime_filter: bool,
    use_chasing_cap: bool,
    use_trend_filter: bool,
    capital: float,
    risk_pct: float,
    max_alloc_pct: float,
    max_positions: int,
    max_hold_days: int,
    brokerage: float,
    slippage_bps: float,
    dp_charge_sell: float,
) -> tuple[dict, pd.DataFrame]:
    dates = list(nifty_df.index)
    if len(dates) <= 60:
        raise RuntimeError(
            f"Need more than 60 trading days in --period (got {len(dates)})."
        )

    slip = slippage_bps / 10_000.0
    cash = capital
    open_pos: dict[str, dict] = {}
    pending_entries: list[dict] = []
    trades: list[dict] = []
    equity_curve: list[tuple[dt.date, float]] = []
    risk_off_days = 0

    for i in range(60, len(dates)):
        d = dates[i]

        # 1) Fill pending signals from prior close at today's Open
        for order in pending_entries:
            sym = order["ticker"]
            if sym in open_pos or len(open_pos) >= max_positions:
                continue
            sdf = stock_dfs.get(sym)
            if sdf is None or d not in sdf.index:
                continue
            bar = sdf.loc[d]
            raw_open = float(bar["Open"])
            if pd.isna(raw_open) or raw_open <= 0:
                continue

            entry_fill = raw_open * (1.0 + slip)
            equity_now = cash + sum(
                p["qty"] * p["last_close"] for p in open_pos.values()
            )
            plan = build_trade_plan(
                entry_price=entry_fill,
                atr14=order["signal_atr"],
                capital_inr=equity_now,
                risk_pct=risk_pct,
                max_alloc_pct=max_alloc_pct,
            )
            qty = plan["qty"]
            while qty > 0:
                buy_val = qty * entry_fill
                buy_chg = delivery_leg_charges(buy_val, "BUY", brokerage, dp_charge_sell)
                if buy_val + buy_chg <= cash:
                    break
                qty -= 1
            if qty <= 0:
                continue

            buy_val = qty * entry_fill
            buy_chg = delivery_leg_charges(buy_val, "BUY", brokerage, dp_charge_sell)
            cash -= buy_val + buy_chg
            open_pos[sym] = {
                "ticker": sym,
                "signal_date": order["signal_date"],
                "entry_date": d,
                "entry_fill": entry_fill,
                "qty": qty,
                "stop": plan["stop_loss_inr"],
                "target": plan["target_inr"],
                "buy_charges": buy_chg,
                "hold_days": 0,
                "last_close": float(bar["Close"]),
            }
        pending_entries = []

        # 2) Check open positions for exit
        to_close: list[tuple[str, float, str]] = []
        for sym, pos in open_pos.items():
            sdf = stock_dfs.get(sym)
            if sdf is None or d not in sdf.index:
                continue
            bar = sdf.loc[d]
            pos["hold_days"] += 1
            pos["last_close"] = float(bar["Close"])
            o_px = float(bar["Open"])
            l_px = float(bar["Low"])
            h_px = float(bar["High"])
            c_px = float(bar["Close"])

            if o_px <= pos["stop"]:
                to_close.append((sym, o_px * (1.0 - slip), "stop_gap"))
            elif l_px <= pos["stop"]:
                to_close.append((sym, pos["stop"] * (1.0 - slip), "stop"))
            elif h_px >= pos["target"]:
                to_close.append((sym, pos["target"] * (1.0 - slip), "target"))
            elif pos["hold_days"] >= max_hold_days:
                to_close.append((sym, c_px * (1.0 - slip), "max_hold"))

        for sym, exit_fill, reason in to_close:
            pos = open_pos.pop(sym)
            sell_val = pos["qty"] * exit_fill
            sell_chg = delivery_leg_charges(sell_val, "SELL", brokerage, dp_charge_sell)
            cash += sell_val - sell_chg
            buy_val = pos["qty"] * pos["entry_fill"]
            total_chg = pos["buy_charges"] + sell_chg
            net_pnl = (sell_val - sell_chg) - (buy_val + pos["buy_charges"])
            net_pct = (net_pnl / (buy_val + pos["buy_charges"])) * 100.0
            trades.append(
                {
                    "strategy": label,
                    "ticker": sym,
                    "signal_date": pos["signal_date"].isoformat(),
                    "entry_date": pos["entry_date"].isoformat(),
                    "exit_date": d.isoformat(),
                    "hold_days": pos["hold_days"],
                    "qty": pos["qty"],
                    "entry_price": round(pos["entry_fill"], 2),
                    "exit_price": round(exit_fill, 2),
                    "stop": round(pos["stop"], 2),
                    "target": round(pos["target"], 2),
                    "exit_reason": reason,
                    "charges_inr": round(total_chg, 2),
                    "net_pnl_inr": round(net_pnl, 2),
                    "net_return_pct": round(net_pct, 2),
                }
            )

        # 3) Mark-to-market equity
        equity = cash + sum(p["qty"] * p["last_close"] for p in open_pos.values())
        equity_curve.append((d, equity))

        # 4) Queue signals for next trading day
        if i >= len(dates) - 1:
            continue
        slots_free = max_positions - len(open_pos)
        if slots_free <= 0:
            continue

        n_row = nifty_df.loc[d]
        regime_ok = (
            pd.notna(n_row["sma50"]) and float(n_row["Close"]) > float(n_row["sma50"])
        )
        if use_regime_filter and not regime_ok:
            risk_off_days += 1
            continue

        ranked = []
        for sym, sdf in stock_dfs.items():
            if sym in open_pos or d not in sdf.index:
                continue
            r = sdf.loc[d]
            if pd.isna(r["sma50"]) or pd.isna(r["atr14"]) or pd.isna(r["rsi14"]):
                continue
            if float(r["avg_vol_20"]) <= 0 or float(r["atr14"]) <= 0:
                continue
            if use_trend_filter and not bool(r["trend_ok"]):
                continue
            if use_chasing_cap and not bool(r["chasing_ok"]):
                continue
            ranked.append((float(r["score"]), sym, float(r["atr14"])))

        ranked.sort(key=lambda x: x[0], reverse=True)
        for _, sym, sig_atr in ranked[:slots_free]:
            pending_entries.append(
                {"ticker": sym, "signal_date": d, "signal_atr": sig_atr}
            )

    # Close remaining positions on final day
    final_date = dates[-1]
    for sym, pos in list(open_pos.items()):
        exit_fill = pos["last_close"] * (1.0 - slip)
        sell_val = pos["qty"] * exit_fill
        sell_chg = delivery_leg_charges(sell_val, "SELL", brokerage, dp_charge_sell)
        cash += sell_val - sell_chg
        buy_val = pos["qty"] * pos["entry_fill"]
        total_chg = pos["buy_charges"] + sell_chg
        net_pnl = (sell_val - sell_chg) - (buy_val + pos["buy_charges"])
        net_pct = (net_pnl / (buy_val + pos["buy_charges"])) * 100.0
        trades.append(
            {
                "strategy": label,
                "ticker": sym,
                "signal_date": pos["signal_date"].isoformat(),
                "entry_date": pos["entry_date"].isoformat(),
                "exit_date": final_date.isoformat(),
                "hold_days": pos["hold_days"],
                "qty": pos["qty"],
                "entry_price": round(pos["entry_fill"], 2),
                "exit_price": round(exit_fill, 2),
                "stop": round(pos["stop"], 2),
                "target": round(pos["target"], 2),
                "exit_reason": "end_of_test",
                "charges_inr": round(total_chg, 2),
                "net_pnl_inr": round(net_pnl, 2),
                "net_return_pct": round(net_pct, 2),
            }
        )
    open_pos.clear()
    if equity_curve:
        equity_curve[-1] = (final_date, cash)

    trades_df = pd.DataFrame(trades)
    eq_series = pd.Series(
        [v for _, v in equity_curve], index=[k for k, _ in equity_curve]
    )
    total_ret_pct = ((cash / capital) - 1.0) * 100.0
    cal_days = max(1, (equity_curve[-1][0] - equity_curve[0][0]).days)
    cagr_pct = ((cash / capital) ** (365.25 / cal_days) - 1.0) * 100.0
    max_dd_pct = float(((eq_series / eq_series.cummax()) - 1.0).min() * 100.0)

    if trades_df.empty:
        metrics = {
            "label": label,
            "start": equity_curve[0][0].isoformat(),
            "end": equity_curve[-1][0].isoformat(),
            "final_equity": round(cash, 2),
            "total_ret_pct": round(total_ret_pct, 2),
            "cagr_pct": round(cagr_pct, 2),
            "max_dd_pct": round(max_dd_pct, 2),
            "trades": 0,
            "win_rate_pct": 0.0,
            "avg_win_pct": 0.0,
            "avg_loss_pct": 0.0,
            "profit_factor": "N/A",
            "expectancy_inr": 0.0,
            "total_charges_inr": 0.0,
            "risk_off_days": risk_off_days,
        }
    else:
        wins = trades_df[trades_df["net_pnl_inr"] > 0]
        losses = trades_df[trades_df["net_pnl_inr"] <= 0]
        gross_win = float(wins["net_pnl_inr"].sum())
        gross_loss = float(losses["net_pnl_inr"].sum())
        pf = f"{gross_win / abs(gross_loss):.2f}" if gross_loss < 0 else "inf"
        metrics = {
            "label": label,
            "start": equity_curve[0][0].isoformat(),
            "end": equity_curve[-1][0].isoformat(),
            "final_equity": round(cash, 2),
            "total_ret_pct": round(total_ret_pct, 2),
            "cagr_pct": round(cagr_pct, 2),
            "max_dd_pct": round(max_dd_pct, 2),
            "trades": int(len(trades_df)),
            "win_rate_pct": round((len(wins) / len(trades_df)) * 100.0, 2),
            "avg_win_pct": round(float(wins["net_return_pct"].mean()), 2)
            if not wins.empty
            else 0.0,
            "avg_loss_pct": round(float(losses["net_return_pct"].mean()), 2)
            if not losses.empty
            else 0.0,
            "profit_factor": pf,
            "expectancy_inr": round(float(trades_df["net_pnl_inr"].mean()), 2),
            "total_charges_inr": round(float(trades_df["charges_inr"].sum()), 2),
            "risk_off_days": risk_off_days,
        }
    return metrics, trades_df


def format_report(
    nifty_df: pd.DataFrame,
    universe_source: str,
    stock_count: int,
    results: list[dict],
    args: argparse.Namespace,
) -> str:
    start_date = dt.date.fromisoformat(results[0]["start"])
    end_date = dt.date.fromisoformat(results[0]["end"])
    bench = nifty_df.loc[start_date:end_date, "Close"]
    bench_ret = ((float(bench.iloc[-1]) / float(bench.iloc[0])) - 1.0) * 100.0
    bench_dd = float(((bench / bench.cummax()) - 1.0).min() * 100.0)
    cal_days = max(1, (end_date - start_date).days)
    bench_cagr = (
        (float(bench.iloc[-1]) / float(bench.iloc[0])) ** (365.25 / cal_days) - 1.0
    ) * 100.0

    lines = [
        f"## Nifty 50 Backtest Report ({start_date} to {end_date})",
        "",
        f"- **Universe:** {stock_count} tickers ({universe_source})",
        f"- **Capital:** ₹{args.capital:,.0f} | **Risk/trade:** {args.risk_pct:g}% | **Max alloc:** {args.max_alloc:g}% | **Max hold:** {args.max_hold}d",
        f"- **Assumptions:** Next-day Open fills, {args.slippage_bps:g} bps slippage/side, ₹{args.brokerage:g} brokerage/order, ₹{args.dp_charge:g} sell DP charge + FY 2026-27 NSE delivery charges",
        f"- **^NSEI Buy & Hold:** `{bench_ret:+.2f}%` total (`{bench_cagr:+.2f}%` CAGR, `{bench_dd:.2f}%` max drawdown)",
        "",
        "| Strategy | Final ₹ | Return | CAGR | Max DD | Trades | Win Rate | Avg Win / Loss | Profit Factor | Charges ₹ |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in results:
        lines.append(
            f"| {m['label']} | ₹{m['final_equity']:,.0f} | {m['total_ret_pct']:+.2f}% | "
            f"{m['cagr_pct']:+.2f}% | {m['max_dd_pct']:.2f}% | {m['trades']} | "
            f"{m['win_rate_pct']:.1f}% | {m['avg_win_pct']:+.2f}% / {m['avg_loss_pct']:+.2f}% | "
            f"{m['profit_factor']} | ₹{m['total_charges_inr']:,.0f} |"
        )
    lines.extend(
        [
            "",
            "> **Limitations:** Testing current Nifty 50 constituents backward introduces survivorship bias (past stocks dropped from the index are missing), so treat returns conservatively. Historical news headlines and quarterly results dates are not replayed.",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backtest Nifty 50 V1 vs V2 momentum rules."
    )
    parser.add_argument("--period", default="3y", help="yfinance period, e.g. 2y, 3y, 5y")
    parser.add_argument("--capital", type=float, default=DEFAULT_CAPITAL_INR)
    parser.add_argument("--risk-pct", type=float, default=DEFAULT_RISK_PCT)
    parser.add_argument("--max-alloc", type=float, default=DEFAULT_MAX_ALLOC_PCT)
    parser.add_argument("--max-hold", type=int, default=20)
    parser.add_argument(
        "--brokerage", type=float, default=0.0, help="Brokerage per order in INR"
    )
    parser.add_argument("--slippage-bps", type=float, default=5.0)
    parser.add_argument("--dp-charge", type=float, default=15.34)
    parser.add_argument("--save-csv", default="backtest_trades.csv")
    parser.add_argument("--summary-md", default="")
    args = parser.parse_args()

    tickers, _, _, universe_source = fetch_nifty50_universe()
    print(f"Downloading {args.period} history for ^NSEI and {len(tickers)} stocks...")
    nifty_df, stock_dfs = download_history(tickers, args.period)
    print(f"Loaded {len(stock_dfs)} valid tickers.")

    v1_metrics, v1_trades = run_simulation(
        label="V1 Baseline (always pick 2)",
        nifty_df=nifty_df,
        stock_dfs=stock_dfs,
        use_regime_filter=False,
        use_chasing_cap=False,
        use_trend_filter=False,
        capital=args.capital,
        risk_pct=args.risk_pct,
        max_alloc_pct=args.max_alloc,
        max_positions=2,
        max_hold_days=args.max_hold,
        brokerage=args.brokerage,
        slippage_bps=args.slippage_bps,
        dp_charge_sell=args.dp_charge,
    )
    v2_metrics, v2_trades = run_simulation(
        label="V2 Upgraded (regime + chasing)",
        nifty_df=nifty_df,
        stock_dfs=stock_dfs,
        use_regime_filter=True,
        use_chasing_cap=True,
        use_trend_filter=True,
        capital=args.capital,
        risk_pct=args.risk_pct,
        max_alloc_pct=args.max_alloc,
        max_positions=2,
        max_hold_days=args.max_hold,
        brokerage=args.brokerage,
        slippage_bps=args.slippage_bps,
        dp_charge_sell=args.dp_charge,
    )

    report = format_report(
        nifty_df, universe_source, len(stock_dfs), [v1_metrics, v2_metrics], args
    )
    print("\n" + report + "\n")

    all_trades = pd.concat([v1_trades, v2_trades], ignore_index=True)
    if args.save_csv and not all_trades.empty:
        all_trades.to_csv(args.save_csv, index=False)
        print(f"Saved trade log to {args.save_csv} ({len(all_trades)} rows).")

    if args.summary_md:
        pathlib.Path(args.summary_md).write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
