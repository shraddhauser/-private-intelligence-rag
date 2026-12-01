"""
PII leakage evaluation for the regex scrubber.

Usage:
    python -m scripts.leakage_eval

Reads tests/fixtures/pii_cases.json and writes results/leakage_eval.json.

Scoring, per expected PII value:
  * caught  - the value and all of its identifying fragments are gone from the
              sanitized text.
  * missed  - the full value, or any identifying fragment of it, is still
              there (a partial scrub such as "Dr. <PERSON_1>é" counts as missed).
    Identifying fragments: every run of 3+ digits; every word of 3+ letters
    except generic street/title words; for emails, the local part.
  * false positive - a replaced span that does not overlap any expected PII
              value (for 'negative' cases, every replacement).
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts._common import REPO_ROOT, RESULTS_DIR, run_metadata, write_json  # noqa: E402
from src.privacy.entity_vault import EphemeralEntityVault  # noqa: E402
from src.privacy.pii_scrubber import PIIScrubber  # noqa: E402

CASES_PATH = REPO_ROOT / "tests" / "fixtures" / "pii_cases.json"
GENERIC_WORDS = {
    "street", "avenue", "road", "room", "suite", "building", "terrace", "way", "blvd", "dot", "four", "one", "five",
    "com", "org", "net", "example",
}


def fragments(value: str, pii_type: str) -> List[str]:
    frags = set(re.findall(r"\d{3,}", value))
    frags.update(w for w in re.findall(r"[^\W\d_]{3,}", value) if w.lower() not in GENERIC_WORDS)
    if pii_type == "EMAIL":
        local = re.split(r"\s*(?:@|\[at\]|\(at\))\s*", value)[0]
        if local:
            frags.add(local)
    return sorted(frags)


def _overlaps(raw: str, expected_values: List[str]) -> bool:
    raw_l = raw.lower()
    for v in expected_values:
        v_l = v.lower()
        if raw_l in v_l or v_l in raw_l:
            return True
    return False


def evaluate(cases: List[Dict]) -> Dict:
    per_case = []
    for case in cases:
        vault = EphemeralEntityVault()
        sanitized = PIIScrubber(vault).scrub(case["text"]).sanitized_text
        expected_values = [p["value"] for p in case["pii"]]

        entities = []
        for p in case["pii"]:
            leaked = [f for f in fragments(p["value"], p["type"]) if f in sanitized]
            if p["value"] in sanitized and p["value"] not in leaked:
                leaked.insert(0, p["value"])
            entities.append({"type": p["type"], "value": p["value"], "caught": not leaked, "leaked_fragments": leaked})

        replaced = list(vault.get_audit_manifest().values())
        false_positives = [r for r in replaced if not _overlaps(r, expected_values)]
        per_case.append({
            "id": case["id"],
            "category": case["category"],
            "sanitized": sanitized,
            "entities": entities,
            "false_positives": false_positives,
        })
    return per_case


def summarise(rows: List[Dict]) -> Dict:
    ents = [e for r in rows for e in r["entities"]]
    caught = sum(e["caught"] for e in ents)
    return {
        "cases": len(rows),
        "pii_entities": len(ents),
        "caught": caught,
        "missed": len(ents) - caught,
        "recall": round(caught / len(ents), 4) if ents else None,
        "false_positives": sum(len(r["false_positives"]) for r in rows),
        "cases_with_any_leak": sum(any(not e["caught"] for e in r["entities"]) for r in rows),
    }


def main(argv=None) -> Dict:
    parser = argparse.ArgumentParser(description="Measure PII leakage of the scrubber on the fixture set.")
    parser.add_argument("--out", default=str(RESULTS_DIR / "leakage_eval.json"))
    args = parser.parse_args(argv)

    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]
    rows = evaluate(cases)
    categories = sorted({r["category"] for r in rows})
    payload = {
        "metadata": run_metadata("python -m scripts.leakage_eval " + " ".join(argv or sys.argv[1:])),
        "dataset": {"file": "tests/fixtures/pii_cases.json", "n_cases": len(cases)},
        "overall": summarise(rows),
        "by_category": {c: summarise([r for r in rows if r["category"] == c]) for c in categories},
        "missed": [
            {"id": r["id"], "category": r["category"], "type": e["type"], "value": e["value"],
             "leaked_fragments": e["leaked_fragments"]}
            for r in rows for e in r["entities"] if not e["caught"]
        ],
        "false_positive_details": [
            {"id": r["id"], "category": r["category"], "replaced": fp} for r in rows for fp in r["false_positives"]
        ],
        "per_case": rows,
    }
    out = write_json(Path(args.out), payload)

    o = payload["overall"]
    print(f"Leakage eval: {o['cases']} cases, {o['pii_entities']} PII values")
    print(f"{'category':<12} {'cases':>5} {'PII':>4} {'caught':>6} {'missed':>6} {'recall':>7} {'FP':>3}")
    for name, s in list(payload["by_category"].items()) + [("OVERALL", o)]:
        recall = f"{s['recall']:.3f}" if s["recall"] is not None else "  n/a"
        print(f"{name:<12} {s['cases']:>5} {s['pii_entities']:>4} {s['caught']:>6} {s['missed']:>6} {recall:>7} "
              f"{s['false_positives']:>3}")
    print(f"Wrote {out}")
    return payload


if __name__ == "__main__":
    main()
