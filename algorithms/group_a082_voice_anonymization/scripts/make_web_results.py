"""Turn the rebuilt table into the JSON that webapp/server.py serves.

    python scripts/make_web_results.py --table ../results/table1.json \
        --attack <work/bonus/attack_mix0p4.json> --sysclf <work/bonus/sysclf_eval.json> \
        --out ../webapp

Writes
    results.json   list of rows for GET /api/results  (row, name, paper, ours, verdict)
    bonus.json     {"mix_separated", "mix_single", "mix_knn_only", "mix_layers", "sysclf_accuracy"}

`ours` is null when the evaluation does not exist yet, which is what the page
renders as "待测". Tolerances are copied from a082/eval/targets.py so that this
script stays standard-library only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path

ATTACK_KEYS = {"mix_single", "mix_separated", "mix_knn_only", "mix_layers"}
SYSCLF_KEYS = {"sysclf_accuracy"}

SUFFIX_TO_ROW = {
    "_orig": "0", "_knn1": "1", "_knn2": "2", "_knn3d18": "3", "_knn3": "3",
    "_tts": "4", "_mix0p2": "mix0.2", "_mix0p325": "mix0.325", "_mix0p4": "mix0.4",
    "_wc5": "5", "_wc6": "6", "_wc7": "7", "_wc8": "8",
}
NAMES = {
    "0": "原始语音", "1": "kNN-VC", "2": "+ 长度扰动", "3": "+ 长度扰动 + 特征加噪",
    "4": "Whisper → Piper 级联", "mix0.2": "混合 p = 0.2", "mix0.325": "混合 p = 0.325",
    "mix0.4": "混合 p = 0.4", "5": "WavLM 转换（基础）", "6": "+ 说话人对抗",
    "7": "+ 离散目标", "8": "+ 两者",
}
# a082/eval/targets.py, rows without an entry fall back to the defaults below
TOLERANCE = {
    "0": {"EER": 0.05, "UAR": 0.05, "WER": 0.05},
    "1": {"EER": 1.5, "UAR": 2.0, "WER": 0.3},
    "2": {"EER": 1.5, "UAR": 2.0, "WER": 0.3},
    "3": {"EER": 4.0, "UAR": 3.0, "WER": 2.0},
    "4": {"eer_min": 45.0, "UAR": 2.0, "WER": 0.4},
    "mix0.2": {"EER": 3.0, "UAR": 2.0, "WER": 0.3},
    "mix0.325": {"EER": 3.0, "UAR": 2.0, "WER": 0.3},
    "mix0.4": {"EER": 3.0, "UAR": 2.0, "WER": 0.3},
    "5": {"EER": 3.0, "UAR": 3.0, "WER": 1.0},
}
DEFAULT_TOL = {"EER": 3.0, "UAR": 3.0, "WER": 2.0}
WER_CLOSE = 1.0   # a082/eval/targets.py: row 8 vs row 7, "WER close to row 7"


def qualitative(row: str, ours: dict, by_row: dict) -> str | None:
    """The paper's qualitative claims for rows 6-8 (same checks as a082/eval/targets.qualitative)."""
    ref = {"6": "5", "7": "5", "8": "7"}.get(row)
    if not ref or not ours or ours.get("EER") is None or ours.get("WER") is None:
        return None
    base = by_row.get(ref)
    if not base or base.get("EER") is None or base.get("WER") is None:
        return "missing ref"
    eer, wer, be, bw = ours["EER"], ours["WER"], base["EER"], base["WER"]
    checks = {"6": [eer > be, wer > bw], "7": [eer > be, wer >= 6.0],
              "8": [eer >= be, abs(wer - bw) <= WER_CLOSE]}[row]
    return "ok" if all(checks) else "not met"


def _reject_constant(token: str):
    raise ValueError(f"invalid JSON number: {token}")


def load_json_loose(path: Path):
    """Parse a file that may have log lines around the JSON object."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    try:
        return json.loads(text, parse_constant=_reject_constant)
    except json.JSONDecodeError:
        pass
    dec = json.JSONDecoder(parse_constant=_reject_constant)
    for m in reversed(list(re.finditer(r"^\{", text, re.M))):
        try:
            obj, _ = dec.raw_decode(text, m.start())
            return obj
        except json.JSONDecodeError:
            continue
    raise ValueError(f"no JSON object found in {path}")


def verdict(row: str, ours: dict, paper: dict) -> dict | None:
    """{'EER': 'ok' | 'off by ...', ...}; None when nothing is measured."""
    if not ours or all(ours.get(k) is None for k in ("EER", "UAR", "WER")):
        return None
    tol = TOLERANCE.get(row, DEFAULT_TOL)
    out = {}
    for k in ("EER", "UAR", "WER"):
        a, p = ours.get(k), paper.get(k)
        if a is None or p is None:
            continue
        if k == "EER" and "eer_min" in tol:      # paper value near the 50 % ceiling
            out[k] = "ok" if a >= tol["eer_min"] else f"off by {a - p:+.2f}"
        else:
            d = a - p
            out[k] = "ok" if abs(d) <= tol.get(k, DEFAULT_TOL[k]) else f"off by {d:+.2f}"
    if not out:
        return None
    if len(out) < 3:
        out["incomplete"] = True
    return out


def _metric(value, label: str, maximum: float | None = 100.0) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0 or (maximum is not None and value > maximum)):
        raise ValueError(f"invalid numeric value for {label}: {value!r}")
    return float(value)


def _table_metric(value, label: str, key: str) -> float:
    # Insertions can push word error rates above 100%.
    return _metric(value, label, None if key == "WER" else 100.0)


def _publish(out: Path, results: str, bonus: str | None) -> None:
    """Stage both files, replace individually and roll back on a failed second replace."""
    out.mkdir(parents=True, exist_ok=True)
    target = out / "results.json"
    stage = Path(tempfile.mkdtemp(dir=out, prefix=".web-results-"))
    backup = stage / "previous.json"
    keep_backup = False
    try:
        (stage / "results.json").write_text(results, encoding="utf-8", newline="\n")
        if bonus is not None:
            (stage / "bonus.json").write_text(bonus, encoding="utf-8", newline="\n")
            if target.exists():
                shutil.copy2(target, backup)
        os.replace(stage / "results.json", target)
        if bonus is not None:
            try:
                os.replace(stage / "bonus.json", out / "bonus.json")
            except OSError:
                if backup.exists():
                    try:
                        os.replace(backup, target)
                    except OSError as exc:
                        keep_backup = True
                        raise RuntimeError(f"results.json rollback failed, recover from {backup}") from exc
                else:
                    target.unlink(missing_ok=True)
                raise
    finally:
        if not keep_backup:
            shutil.rmtree(stage, ignore_errors=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", type=Path, required=True, help="results/table1.json")
    ap.add_argument("--attack", type=Path, help="bonus/attack_mix0p4.json (routing analysis)")
    ap.add_argument("--sysclf", type=Path, help="bonus/sysclf_eval.json")
    ap.add_argument("--out", type=Path, required=True, help="webapp directory")
    args = ap.parse_args(argv)

    if not args.table.exists():
        raise FileNotFoundError(f"--table file not found: {args.table}")
    table = json.loads(args.table.read_text(encoding="utf-8"))
    if isinstance(table, dict):
        raw_rows = table.get("rows")
        if not isinstance(raw_rows, list):
            raise ValueError(f"--table dict must contain a 'rows' list: {args.table}")
    elif isinstance(table, list):
        raw_rows = table
    else:
        raise ValueError(f"--table must be a JSON list or object with 'rows': {args.table}")

    rows, seen = [], set()
    for r in raw_rows:
        if not isinstance(r, dict):
            raise ValueError(f"table row must be a JSON object, got {type(r).__name__}")
        row = SUFFIX_TO_ROW.get(r.get("suffix")) or r.get("row")
        if row is None or row not in NAMES or row in seen:
            continue
        seen.add(row)
        if "paper" in r:
            if not isinstance(r["paper"], dict):
                raise ValueError(f"row {row} 'paper' must be a JSON object")
            paper = {k: _table_metric(r["paper"].get(k), f"row {row} paper.{k}", k) for k in ("EER", "UAR", "WER")}
            raw_ours = r.get("ours")
            if raw_ours is not None and not isinstance(raw_ours, dict):
                raise ValueError(f"row {row} 'ours' must be a JSON object or null")
            ours = ({k: round(_table_metric(raw_ours[k], f"row {row} ours.{k}", k), 3) for k in ("EER", "UAR", "WER")
                     if raw_ours.get(k) is not None}
                    if raw_ours and any(raw_ours.get(k) is not None for k in ("EER", "UAR", "WER")) else None)
        else:
            paper = {k: _table_metric(r.get(f"paper_{k.lower()}"), f"row {row} paper_{k.lower()}", k)
                     for k in ("EER", "UAR", "WER")}
            ours = ({k: round(_table_metric(r[k.lower()], f"row {row} {k.lower()}", k), 3) for k in ("EER", "UAR", "WER")
                     if r.get(k.lower()) is not None}
                    if any(r.get(k) is not None for k in ("eer", "uar", "wer")) else None)
        rows.append({"row": row, "suffix": r["suffix"], "name": NAMES[row],
                     "paper": paper, "ours": ours, "verdict": verdict(row, ours or {}, paper)})
    if not rows:
        raise ValueError("--table contains no recognized experiment rows")
    order = {k: i for i, k in enumerate(["0", "1", "2", "3", "4", "mix0.2", "mix0.325", "mix0.4",
                                         "5", "6", "7", "8"])}
    rows.sort(key=lambda x: order[x["row"]])
    by_row = {r["row"]: r["ours"] for r in rows}
    for r in rows:
        if r["row"] in ("6", "7", "8") and r["verdict"] is not None:
            q = qualitative(r["row"], r["ours"], by_row)
            if q is not None:
                r["verdict"]["qualitative"] = q

    for flag, path in (("--attack", args.attack), ("--sysclf", args.sysclf)):
        if path is not None and not path.exists():
            raise FileNotFoundError(f"{flag} file not found: {path}")

    write_bonus = args.attack is not None or args.sysclf is not None
    bonus: dict = {}
    bonus_path = args.out / "bonus.json"
    if write_bonus and bonus_path.exists():
        try:
            existing = json.loads(bonus_path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
        except json.JSONDecodeError as e:
            raise ValueError(f"existing bonus.json is corrupted JSON: {bonus_path}") from e
        if not isinstance(existing, dict):
            raise ValueError(f"existing bonus.json must be a JSON object: {bonus_path}")
        if "sysclf_accuracy" in existing:
            _metric(existing["sysclf_accuracy"], "existing sysclf_accuracy", 1.0)
        for key in ATTACK_KEYS - {"mix_layers"}:
            if key in existing:
                if not isinstance(existing[key], dict):
                    raise ValueError(f"existing {key} must be a JSON object")
                for ratio, value in existing[key].items():
                    _metric(value, f"existing {key}.{ratio}")
        bonus.update(existing)

    if args.attack is not None:
        atk = load_json_loose(args.attack)
        if not isinstance(atk, dict) or not isinstance(atk.get("average"), dict):
            raise ValueError(f"--attack input must be a JSON object with an 'average' object: {args.attack}")
        avg = atk["average"]

        def _atk_val(group: str, key: str) -> float | None:
            grp = avg.get(group)
            if grp is None:
                return None
            if not isinstance(grp, dict):
                raise ValueError(f"--attack average.{group} must be a JSON object")
            val = grp.get(key)
            return None if val is None else _metric(val, f"attack average.{group}.{key}")

        routed = _atk_val("routed", "all")
        single = _atk_val("single", "all")
        knn_only = _atk_val("knn", "all")
        k_single = _atk_val("single", "test_knn")
        new_attack: dict = {}
        if routed is not None:
            new_attack["mix_separated"] = {"0.4": round(routed, 3)}
        if single is not None:
            new_attack["mix_single"] = {"0.4": round(single, 3)}
        if knn_only is not None:
            new_attack["mix_knn_only"] = {"0.4": round(knn_only, 3)}
        # three-layer split of the p = 0.4 EER above the linear interpolation (report 5.1). With the cascade
        # trials uninformative, EER(p) = 100 p/2 + (1-p) EER_K when the global threshold sits at the K trials'
        # equal-error point; the rest of the measured EER is the single-threshold layer.
        k1_eer = (by_row.get("1") or {}).get("EER")
        k4_eer = (by_row.get("4") or {}).get("EER")
        if None not in (k1_eer, k4_eer, single, knn_only, k_single):
            p = 0.4
            ident = lambda e: 100 * p / 2 + (1 - p) * e
            linear = (1 - p) * k1_eer + p * k4_eer
            new_attack["mix_layers"] = {"0.4": {
                "linear": round(linear, 2), "dilution": round(knn_only - linear, 2),
                "poisoning": round(ident(k_single) - knn_only, 2), "threshold": round(single - ident(k_single), 2),
                "rational_estimate": round(ident(k1_eer), 2)}}
        if not new_attack:
            raise ValueError(f"--attack input contains no usable metrics: {args.attack}")
        for k in ATTACK_KEYS:
            bonus.pop(k, None)
        bonus.update(new_attack)

    if args.sysclf is not None:
        clf = load_json_loose(args.sysclf)
        if not isinstance(clf, dict):
            raise ValueError(f"--sysclf input must be a JSON object: {args.sysclf}")
        vals = []
        for split, d in clf.items():
            if not isinstance(d, dict):
                raise ValueError(f"--sysclf entry {split!r} must be a JSON object")
            for k in ("knn", "tts"):
                if k in d and d[k] is not None:
                    vals.append(_metric(d[k], f"sysclf.{split}.{k}", 1.0))
        if not vals:
            raise ValueError(f"--sysclf input contains no usable knn/tts accuracy values: {args.sysclf}")
        for k in SYSCLF_KEYS:
            bonus.pop(k, None)
        bonus["sysclf_accuracy"] = round(sum(vals) / len(vals), 4)

    results_text = json.dumps(rows, ensure_ascii=False, indent=1, allow_nan=False)
    bonus_text = json.dumps(bonus, ensure_ascii=False, indent=1, allow_nan=False) if write_bonus else None

    _publish(args.out, results_text, bonus_text)
    written = [str(args.out / "results.json")]
    if bonus_text is not None:
        written.append(str(bonus_path))

    measured = sum(1 for r in rows if r["ours"])
    print(f"rows {len(rows)} (measured {measured}); bonus: {bonus if write_bonus else '(preserved)'}")
    print("wrote " + " and ".join(written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

