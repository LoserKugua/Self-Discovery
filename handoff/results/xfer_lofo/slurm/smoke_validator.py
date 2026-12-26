"""Run the nezha consistency validator on a few candidates to measure speed and parse rate."""
import json
import os
import pathlib
import random
import sys
import time

sys.path.insert(0, os.getcwd())

from helper import nezha_sampling

N = int(os.environ.get("SMOKE_N", "96"))


def main():
    refs = []
    for path in sorted(pathlib.Path("dataset/data/context_evidence/nezha").rglob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if line.strip():
                    refs.append({"_source_path": str(path), "_source_line": line_no,
                                 "label": json.loads(line).get("label") or {}})
    pos = [r for r in refs if r["label"].get("has_anomaly")]
    neg = [r for r in refs if not r["label"].get("has_anomaly")]
    print(f"evidence records: {len(refs)} (positive {len(pos)}, negative {len(neg)})")
    rng = random.Random(0)
    picked = rng.sample(pos, min(N // 2, len(pos))) + rng.sample(neg, min(N // 2, len(neg)))
    out = pathlib.Path("logs/smoke_validator.jsonl")
    start = time.time()
    accepted, _ = nezha_sampling.validate_candidate_consistency_refs(
        picked, out, os.environ["VALIDATION_LLM_PATH"])
    rows = [json.loads(line) for line in out.open(encoding="utf-8")]
    valid = [r for r in rows if r.get("llm_response_valid")]
    print(f"validated {len(rows)} in {time.time() - start:.0f}s including model load")
    print(f"parsed {len(valid)}/{len(rows)}, accepted {len(accepted)}")
    for flag in (True, False):
        group = [r for r in rows if bool(r["label"].get("has_anomaly")) is flag]
        print(f"label has_anomaly={flag}: accepted "
              f"{sum(1 for r in group if r.get('evidence_consistent_with_label'))}/{len(group)}")


if __name__ == "__main__":
    main()
