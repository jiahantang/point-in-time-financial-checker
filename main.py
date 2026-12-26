#!/usr/bin/env python3
"""
Point-in-Time Financial Statement Checker
==========================================

Checks whether financial-statement values were actually available on a
chosen prediction date, and flags two common forms of look-ahead leakage:

1. NOT_YET_DISCLOSED  -- the report had not been disclosed by the
   prediction date, so no value from it could have been known.
2. SILENT_REVISION    -- the value stored in today's database differs from
   the first-reported value, and the revision only appeared after the
   prediction date. Using today's value back then would have used
   information from the future.

The tool then builds two datasets for the same prediction date:

* HONEST (point-in-time): only reports disclosed on or before the
  prediction date, using the value as first reported (or as revised
  *before* the prediction date, if a revision was already public).
* LEAKY (naive database pull): every record, using today's stored value,
  regardless of disclosure or revision timing.

and contrasts them (coverage, mean signal, changed values, earnings-
surprise sign flips). This demonstrates the mechanism only. The bundled
example data are SYNTHETIC and fictional; they are not market data and
the demo output is not a research result. See README.md for the author's
real-study evaluation numbers and their source.

No third-party dependencies: Python 3.9+ standard library only.

Usage:
    python3 main.py                      # demo on bundled synthetic data
    python3 main.py --date 2024-04-30    # choose the prediction date
    python3 main.py --csv my_data.csv --date 2024-04-30
    python3 main.py --date 2024-04-30 --json report.json
    python3 main.py --interactive        # type a date, see the report
    python3 main.py --self-test          # run built-in checks

CSV columns required:
    company, fiscal_period_end, disclosure_date, metric,
    first_reported_value, current_value
Optional columns:
    revision_date   (date the revised value first became public;
                     empty if never revised)
    expected_value  (consensus/expected value, enables surprise sign check)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE / "example_data_synthetic.csv"
DEFAULT_DATE = "2024-04-30"

REQUIRED_COLUMNS = {
    "company",
    "fiscal_period_end",
    "disclosure_date",
    "metric",
    "first_reported_value",
    "current_value",
}


def parse_date(text: str, field_name: str) -> date:
    try:
        return date.fromisoformat(text.strip())
    except ValueError as exc:
        raise ValueError(
            f"Invalid date in column '{field_name}': {text!r} (expected YYYY-MM-DD)"
        ) from exc


@dataclass
class Record:
    company: str
    fiscal_period_end: date
    disclosure_date: date
    metric: str
    first_reported_value: float
    current_value: float
    revision_date: date | None = None
    expected_value: float | None = None

    @property
    def was_revised(self) -> bool:
        return self.current_value != self.first_reported_value


@dataclass
class CheckedRecord:
    record: Record
    flags: list[str] = field(default_factory=list)
    honest_value: float | None = None  # value knowable on prediction date

    @property
    def usable_honestly(self) -> bool:
        return self.honest_value is not None


def load_records(csv_path: Path) -> list[Record]:
    with csv_path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"{csv_path} is empty or has no header row.")
        missing = REQUIRED_COLUMNS - {name.strip() for name in reader.fieldnames}
        if missing:
            raise ValueError(
                f"{csv_path} is missing required column(s): {sorted(missing)}"
            )
        records: list[Record] = []
        for line_no, row in enumerate(reader, start=2):
            if not row.get("company", "").strip():
                continue  # skip blank lines
            revision_raw = (row.get("revision_date") or "").strip()
            expected_raw = (row.get("expected_value") or "").strip()
            try:
                records.append(
                    Record(
                        company=row["company"].strip(),
                        fiscal_period_end=parse_date(
                            row["fiscal_period_end"], "fiscal_period_end"
                        ),
                        disclosure_date=parse_date(
                            row["disclosure_date"], "disclosure_date"
                        ),
                        metric=row["metric"].strip(),
                        first_reported_value=float(row["first_reported_value"]),
                        current_value=float(row["current_value"]),
                        revision_date=(
                            parse_date(revision_raw, "revision_date")
                            if revision_raw
                            else None
                        ),
                        expected_value=float(expected_raw) if expected_raw else None,
                    )
                )
            except ValueError as exc:
                raise ValueError(f"{csv_path} line {line_no}: {exc}") from exc
    if not records:
        raise ValueError(f"{csv_path} contains no data rows.")
    return records


def check_record(record: Record, prediction_date: date) -> CheckedRecord:
    """Classify one record against the prediction date."""
    checked = CheckedRecord(record=record)

    if record.disclosure_date > prediction_date:
        checked.flags.append("NOT_YET_DISCLOSED")
        # Nothing from this report was knowable yet.
        return checked

    if record.was_revised:
        if record.revision_date is None:
            # Value changed but we do not know when: cannot prove the
            # current value was public on the prediction date.
            checked.flags.append("REVISION_DATE_UNKNOWN")
            checked.honest_value = record.first_reported_value
        elif record.revision_date > prediction_date:
            checked.flags.append("SILENT_REVISION")
            # On the prediction date only the first-reported value existed.
            checked.honest_value = record.first_reported_value
        else:
            checked.flags.append("REVISED_BEFORE_PREDICTION_OK")
            # Revision was already public; current value is legitimate.
            checked.honest_value = record.current_value
    else:
        checked.flags.append("OK")
        checked.honest_value = record.current_value

    return checked


def sign(value: float) -> int:
    return (value > 0) - (value < 0)


def summarise(checked: list[CheckedRecord], prediction_date: date) -> dict:
    honest = [c for c in checked if c.usable_honestly]
    leaky_values = [c.record.current_value for c in checked]
    honest_values = [c.honest_value for c in honest if c.honest_value is not None]

    changed = [
        c
        for c in honest
        if c.honest_value is not None and c.honest_value != c.record.current_value
    ]

    # Earnings-surprise sign flips: honest surprise vs leaky surprise,
    # only where an expected value is available and the record was
    # honestly usable (otherwise the honest surprise does not exist).
    sign_flips = []
    for c in honest:
        exp = c.record.expected_value
        if exp is None or c.honest_value is None:
            continue
        honest_surprise = c.honest_value - exp
        leaky_surprise = c.record.current_value - exp
        if sign(honest_surprise) != sign(leaky_surprise) and honest_surprise != 0:
            sign_flips.append(c)

    def mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    return {
        "prediction_date": prediction_date.isoformat(),
        "total_records": len(checked),
        "honest_usable_records": len(honest),
        "excluded_not_yet_disclosed": sum(
            1 for c in checked if "NOT_YET_DISCLOSED" in c.flags
        ),
        "silent_revision_flags": sum(
            1 for c in checked if "SILENT_REVISION" in c.flags
        ),
        "revision_date_unknown_flags": sum(
            1 for c in checked if "REVISION_DATE_UNKNOWN" in c.flags
        ),
        "values_changed_vs_database": len(changed),
        "surprise_sign_flips": len(sign_flips),
        "mean_value_honest": mean(honest_values),
        "mean_value_leaky": mean(leaky_values),
    }


def format_report(
    checked: list[CheckedRecord], summary: dict, source_label: str
) -> str:
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("Point-in-Time Financial Statement Checker")
    lines.append(f"Prediction date : {summary['prediction_date']}")
    lines.append(f"Data source     : {source_label}")
    lines.append("=" * 72)
    lines.append("")
    lines.append("Per-record check (honest value = what was knowable that day):")
    lines.append("-" * 72)
    header = (
        f"{'Company':<10} {'Period end':<11} {'Disclosed':<11} "
        f"{'First':>9} {'Database':>9} {'Honest':>9}  Flags"
    )
    lines.append(header)
    for c in checked:
        r = c.record
        honest = f"{c.honest_value:>9.2f}" if c.honest_value is not None else f"{'--':>9}"
        lines.append(
            f"{r.company:<10} {r.fiscal_period_end.isoformat():<11} "
            f"{r.disclosure_date.isoformat():<11} "
            f"{r.first_reported_value:>9.2f} {r.current_value:>9.2f} {honest}  "
            f"{', '.join(c.flags)}"
        )
    lines.append("-" * 72)
    lines.append("")
    lines.append("Honest (point-in-time) vs leaky (naive database pull):")
    lines.append(f"  Total records                 : {summary['total_records']}")
    lines.append(
        f"  Usable honestly on that date  : {summary['honest_usable_records']}"
    )
    lines.append(
        "  Excluded, not yet disclosed   : "
        f"{summary['excluded_not_yet_disclosed']}"
    )
    lines.append(
        f"  Silent-revision leak flags    : {summary['silent_revision_flags']}"
    )
    lines.append(
        "  Revision date unknown flags   : "
        f"{summary['revision_date_unknown_flags']}"
    )
    lines.append(
        "  Values differing from database: "
        f"{summary['values_changed_vs_database']}"
    )
    lines.append(
        f"  Earnings-surprise sign flips  : {summary['surprise_sign_flips']}"
    )
    mh, ml = summary["mean_value_honest"], summary["mean_value_leaky"]
    lines.append(
        f"  Mean value, honest dataset    : {mh:.2f}" if mh is not None
        else "  Mean value, honest dataset    : n/a (no usable records)"
    )
    lines.append(f"  Mean value, leaky dataset     : {ml:.2f}")
    lines.append("")
    lines.append(
        "Reading this: any NOT_YET_DISCLOSED or SILENT_REVISION record means a"
    )
    lines.append(
        "model trained on today's database values would partly be learning from"
    )
    lines.append(
        "information that did not exist on the prediction date. Backtest"
    )
    lines.append(
        "performance built on such data is not evidence the model would have"
    )
    lines.append("worked in real time. This tool makes no investment recommendation.")
    return "\n".join(lines)


def run(csv_path: Path, prediction_date: date, source_label: str) -> tuple[str, dict]:
    records = load_records(csv_path)
    checked = [check_record(r, prediction_date) for r in records]
    summary = summarise(checked, prediction_date)
    return format_report(checked, summary, source_label), summary


def self_test() -> int:
    """Built-in checks on hand-built cases with known answers."""
    pred = date(2024, 4, 30)
    cases = [
        # Disclosed, never revised -> OK, honest = current.
        Record("T1", date(2023, 12, 31), date(2024, 3, 20), "net_profit",
               100.0, 100.0),
        # Not yet disclosed -> excluded.
        Record("T2", date(2023, 12, 31), date(2024, 5, 15), "net_profit",
               80.0, 80.0),
        # Revised after prediction date -> silent-revision leak,
        # honest value must be the first-reported 50, not 90.
        Record("T3", date(2023, 12, 31), date(2024, 3, 25), "net_profit",
               50.0, 90.0, revision_date=date(2025, 3, 28),
               expected_value=70.0),
        # Revised before prediction date -> current value is legitimate.
        Record("T4", date(2022, 12, 31), date(2023, 3, 20), "net_profit",
               60.0, 55.0, revision_date=date(2024, 3, 22)),
        # Changed value, unknown revision date -> conservative flag.
        Record("T5", date(2023, 12, 31), date(2024, 4, 10), "net_profit",
               40.0, 45.0),
    ]
    checked = [check_record(r, pred) for r in cases]
    by_company = {c.record.company: c for c in checked}

    assert by_company["T1"].flags == ["OK"]
    assert by_company["T1"].honest_value == 100.0
    assert by_company["T2"].flags == ["NOT_YET_DISCLOSED"]
    assert by_company["T2"].honest_value is None
    assert by_company["T3"].flags == ["SILENT_REVISION"]
    assert by_company["T3"].honest_value == 50.0
    assert by_company["T4"].flags == ["REVISED_BEFORE_PREDICTION_OK"]
    assert by_company["T4"].honest_value == 55.0
    assert by_company["T5"].flags == ["REVISION_DATE_UNKNOWN"]
    assert by_company["T5"].honest_value == 40.0

    summary = summarise(checked, pred)
    assert summary["total_records"] == 5
    assert summary["honest_usable_records"] == 4
    assert summary["excluded_not_yet_disclosed"] == 1
    assert summary["silent_revision_flags"] == 1
    # T3: honest surprise 50-70 = -20, leaky surprise 90-70 = +20 -> flip.
    assert summary["surprise_sign_flips"] == 1

    # Bundled synthetic example must load and produce a sane report.
    report, demo_summary = run(
        DEFAULT_CSV, date.fromisoformat(DEFAULT_DATE), "synthetic example"
    )
    assert demo_summary["total_records"] > 0
    assert "SILENT_REVISION" in report
    assert "NOT_YET_DISCLOSED" in report

    print("Self-test passed: all classification, summary and demo checks OK.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Check whether financial-statement values were actually "
            "available on a prediction date (point-in-time / leakage check)."
        )
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV,
        help="Input CSV (default: bundled SYNTHETIC example data)",
    )
    parser.add_argument(
        "--date",
        default=DEFAULT_DATE,
        help=f"Prediction date YYYY-MM-DD (default: {DEFAULT_DATE})",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Also write the summary as JSON to this path",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Ask for a prediction date interactively",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in checks and exit",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()

    date_text = args.date
    if args.interactive:
        print("Point-in-Time Financial Statement Checker (synthetic demo data)")
        date_text = input(
            f"Prediction date YYYY-MM-DD [{DEFAULT_DATE}]: "
        ).strip() or DEFAULT_DATE

    try:
        prediction_date = parse_date(date_text, "--date")
        is_default = args.csv.resolve() == DEFAULT_CSV.resolve()
        source_label = (
            "example_data_synthetic.csv (SYNTHETIC, fictional companies)"
            if is_default
            else str(args.csv)
        )
        report, summary = run(args.csv, prediction_date, source_label)
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(report)
    if args.json is not None:
        args.json.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"\nSummary JSON written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
