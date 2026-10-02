"""
The trial ledger: every run, logged, hash-chained, and counted.

WHY THIS IS THE MOST IMPORTANT FILE IN THE RESEARCH LAYER
---------------------------------------------------------
DSR charges you for every configuration you tried. That bill is only honest if
the count is honest, and a count kept in someone's head is always low. So the
count is not kept anywhere except here: `Experiment` appends one line per run
and reads the total back to set the DSR hurdle. There is no way to run a scored
experiment without being counted.

Two further rules, both from the crypto project's process notes:

  PRE-REGISTRATION   A variant must exist in config/preregistration.json, with
                     exactly the parameters it runs with, before it is scored.
                     Anything else is run as exploratory=True: allowed, logged,
                     counted, and never eligible to pass the gate.

  ONE LOOK AT THE HOLDOUT   phase="holdout" is permitted once per hypothesis,
                     only for a variant already run in research. A second
                     holdout run raises.

Each line carries sha256(previous line hash + this line's body), so editing or
deleting a past trial breaks the chain and `verify()` reports where.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

from quantsys.research.config import ROOT

DEFAULT_LEDGER = ROOT / "research_log" / "trials.jsonl"
DEFAULT_PREREG = ROOT / "config" / "preregistration.json"


class LedgerError(RuntimeError):
    pass


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


class TrialLedger:
    def __init__(self, path: str | Path | None = None, prereg: str | Path | None = None):
        self.path = Path(path) if path else DEFAULT_LEDGER
        self.prereg_path = Path(prereg) if prereg else DEFAULT_PREREG

    # --------------------------------------------------------------- reading
    def rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    def verify(self) -> tuple[bool, int | None]:
        """(ok, first_bad_index)."""
        prev = ""
        for i, r in enumerate(self.rows()):
            body = {k: v for k, v in r.items() if k != "hash"}
            h = hashlib.sha256((prev + _canon(body)).encode()).hexdigest()
            if h != r.get("hash") or body.get("prev") != prev:
                return False, i
            prev = h
        return True, None

    def research_trials(self) -> list[dict]:
        return [r for r in self.rows() if r.get("phase") == "research"]

    def trial_srs(self) -> list[float]:
        return [r["best_path_sr"] for r in self.research_trials()
                if isinstance(r.get("best_path_sr"), (int, float))]

    # -------------------------------------------------------- pre-registration
    def prereg(self) -> dict:
        if not self.prereg_path.exists():
            return {"hypotheses": {}}
        return json.loads(self.prereg_path.read_text(encoding="utf-8"))

    def registered(self, variant: str) -> dict | None:
        for h in self.prereg().get("hypotheses", {}).values():
            v = h.get("variants", {}).get(variant)
            if v is not None:
                return v
        return None

    def check(self, hypothesis: str, variant: str, params: dict, phase: str,
              exploratory: bool) -> None:
        """Raise unless this run is allowed. Called BEFORE any scoring."""
        if exploratory:
            if phase == "holdout":
                raise LedgerError("Exploratory runs never touch the holdout.")
            return
        reg = self.registered(variant)
        if reg is None:
            raise LedgerError(
                f"{variant} is not in {self.prereg_path.name}. Register it before "
                "scoring, or pass exploratory=True (logged, counted, cannot pass).")
        reg_params = reg.get("params", {})
        if _canon(reg_params) != _canon(params):
            raise LedgerError(
                f"{variant} params differ from the registered spec.\n"
                f"  registered: {_canon(reg_params)}\n  running:    {_canon(params)}\n"
                "A changed parameter is a new variant: register it under a new id.")
        if phase == "holdout":
            done = [r for r in self.rows()
                    if r.get("phase") == "holdout" and r.get("hypothesis") == hypothesis]
            if done:
                raise LedgerError(f"{hypothesis} already used its one holdout run "
                                  f"({done[0]['variant']} at {done[0]['at']}).")
            ran = [r for r in self.research_trials() if r.get("variant") == variant]
            if not ran:
                raise LedgerError(f"{variant} has no research run; the holdout is "
                                  "only for a variant chosen in research.")

    # --------------------------------------------------------------- writing
    def append(self, record: dict) -> dict:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rows = self.rows()
        prev = rows[-1]["hash"] if rows else ""
        body = dict(record)
        body["at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        body["prev"] = prev
        body["trial_no"] = len(rows) + 1
        body["hash"] = hashlib.sha256((prev + _canon(body)).encode()).hexdigest()
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(_canon(body) + "\n")
            fh.flush()
        return body
