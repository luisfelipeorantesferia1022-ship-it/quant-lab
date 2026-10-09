"""
Run every pre-registered research variant, in order, and summarise the ledger.

    py hypotheses\\run_research.py                 all 11 variants (about 30-40 minutes)
    py hypotheses\\run_research.py H1.a H4.b       only these
    py hypotheses\\run_research.py --summary       just print the ledger table
    py hypotheses\\run_research.py --dry-run       everything on synthetic data

Each real run is one trial on research_log/trials.jsonl. Re-running a variant
is allowed but is logged and counted again, which raises the bar for every
later result. Run each one once.
"""

from __future__ import annotations

import argparse
import importlib
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import ROOT                                        # noqa: E402
from quantsys.research import TrialLedger                      # noqa: E402

ORDER = ["H1.a", "H1.b", "H1.c", "H4.a", "H4.b", "H3.a", "H3.b", "H3.c",
         "H2.a", "H2.b", "H2.c"]
B3 = ["H1.a.S", "H1.b.S", "H1.c.S", "H4.a.S", "H4.b.S", "H2.a.S", "H2.b.S", "H2.c.S"]
MODULES = {"H1": "h1_oversold", "H2": "h2_pairs", "H3": "h3_etf_ml", "H4": "h4_reversal"}


def summary(ledger: TrialLedger) -> str:
    rows = ledger.rows()
    ok, bad = ledger.verify()
    lines = [f"# Research ledger: {len(rows)} entries, chain {'intact' if ok else f'BROKEN at {bad}'}",
             "",
             "| # | variant | phase | events | traded | net mean | t | DSR | zero-cost mean | verdict |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        def f(k, fmt):
            v = r.get(k)
            return fmt.format(v) if isinstance(v, (int, float)) else "-"
        lines.append(
            f"| {r['trial_no']} | {r['variant']} | {r['phase']} | {f('n_events', '{:d}')} | "
            f"{f('n_traded', '{:d}')} | {f('mean_net', '{:+.3%}')} | {f('t_net', '{:+.2f}')} | "
            f"{f('dsr', '{:.3f}')} | {f('mean_zero_cost', '{:+.3%}')} | {r['verdict']} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="*")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--b3", action="store_true", help="the 8 Sharadar re-runs (amendment B3)")
    a = ap.parse_args()
    if a.summary:
        print(summary(TrialLedger()))
        return
    todo = a.variants or (B3 if a.b3 else ORDER)
    for v in todo:
        mod = importlib.import_module(MODULES[v.split(".")[0]])
        print(f"\n{'#' * 78}\n# {v}\n{'#' * 78}")
        try:
            mod.main([v] + (["--dry-run"] if a.dry_run else []))
        except SystemExit as exc:
            print(f"   {v} stopped: {exc}")
        except Exception:                                        # noqa: BLE001
            traceback.print_exc()
    if not a.dry_run:
        text = summary(TrialLedger())
        out = ROOT / "research_log" / "summary.md"
        out.parent.mkdir(exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print("\n" + text)


if __name__ == "__main__":
    main()
