import csv
import datetime as dt
import pathlib

DATA_DIR = pathlib.Path(__file__).with_name("data")
PICKS_CSV = DATA_DIR / "picks_log.csv"
RUNS_CSV = DATA_DIR / "runs_log.csv"

PICK_COLUMNS = [
    "pick_id",
    "signal_date",
    "run_date",
    "ticker",
    "sector",
    "ai_source",
    "score",
    "rsi14",
    "return_20d_pct",
    "vol_ratio_5v20",
    "signal_close_inr",
    "atr14_inr",
    "planned_stop_inr",
    "planned_target_inr",
    "qty",
    "status",
    "entry_date",
    "entry_price_inr",
    "exit_date",
    "exit_price_inr",
    "exit_reason",
    "hold_days",
    "gross_return_pct",
    "charges_inr",
    "net_pnl_inr",
    "net_return_pct",
    "nifty_return_pct",
]

RUN_COLUMNS = [
    "run_date",
    "bar_date",
    "regime",
    "nifty_close",
    "status",
    "picks_count",
    "skipped_earnings",
]


def delivery_leg_charges(
    value: float,
    side: str,
    brokerage_per_order: float = 0.0,
    dp_charge_sell: float = 15.34,
) -> float:
    """Compute one leg of NSE cash equity delivery charges (FY 2026-27 defaults)."""
    if value <= 0:
        return 0.0
    stt = round(value * 0.001)  # 0.1% buy and sell, rounded to nearest rupee
    txn = value * 0.0000307     # NSE cash equity transaction charge: 0.00307%
    sebi = value * 0.000001     # Rs 10 per crore
    stamp = round(value * 0.00015) if side == "BUY" else 0.0  # 0.015% buy side
    gst = (brokerage_per_order + txn + sebi) * 0.18
    dp = dp_charge_sell if side == "SELL" else 0.0
    return brokerage_per_order + stt + txn + sebi + stamp + gst + dp


def read_csv_rows(path: pathlib.Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def write_csv_rows(
    path: pathlib.Path,
    columns: list[str],
    rows: list[dict],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in columns})


def append_picks(
    run_date: dt.date,
    selected_candidates: list[dict],
    ai_source: str,
    path: pathlib.Path = PICKS_CSV,
) -> int:
    """Append newly generated picks without duplicating existing pick_ids."""
    rows = read_csv_rows(path)
    existing_ids = {r.get("pick_id", "") for r in rows}
    added = 0

    for c in selected_candidates:
        signal_date = c["as_of"]
        ticker = c["ticker"]
        pick_id = f"{signal_date}_{ticker}"
        if pick_id in existing_ids:
            continue

        tp = c["trade_plan"]
        rows.append(
            {
                "pick_id": pick_id,
                "signal_date": signal_date,
                "run_date": run_date.isoformat(),
                "ticker": ticker,
                "sector": c.get("sector", ""),
                "ai_source": ai_source,
                "score": c["score"],
                "rsi14": c["rsi14"],
                "return_20d_pct": c["return_20d_pct"],
                "vol_ratio_5v20": c["vol_ratio_5v20"],
                "signal_close_inr": tp["entry_ref_inr"],
                "atr14_inr": tp["atr14_inr"],
                "planned_stop_inr": tp["stop_loss_inr"],
                "planned_target_inr": tp["target_inr"],
                "qty": tp["qty"],
                "status": "PENDING_ENTRY",
                "entry_date": "",
                "entry_price_inr": "",
                "exit_date": "",
                "exit_price_inr": "",
                "exit_reason": "PENDING",
                "hold_days": "0",
                "gross_return_pct": "",
                "charges_inr": "",
                "net_pnl_inr": "",
                "net_return_pct": "",
                "nifty_return_pct": "",
            }
        )
        existing_ids.add(pick_id)
        added += 1

    if added > 0 or not path.exists():
        write_csv_rows(path, PICK_COLUMNS, rows)
    return added


def append_run_log(
    run_date: dt.date,
    bar_date: str,
    regime: str,
    nifty_close: float | str,
    status: str,
    picks_count: int,
    skipped_earnings: list[str] | None = None,
    path: pathlib.Path = RUNS_CSV,
) -> None:
    """Log one row per IST run date (updates in place if re-run same day)."""
    rows = read_csv_rows(path)
    run_key = run_date.isoformat()
    record = {
        "run_date": run_key,
        "bar_date": bar_date,
        "regime": regime,
        "nifty_close": nifty_close,
        "status": status,
        "picks_count": str(picks_count),
        "skipped_earnings": "; ".join(skipped_earnings or []),
    }

    updated = False
    for idx, row in enumerate(rows):
        if row.get("run_date") == run_key:
            rows[idx] = record
            updated = True
            break
    if not updated:
        rows.append(record)

    write_csv_rows(path, RUN_COLUMNS, rows)
