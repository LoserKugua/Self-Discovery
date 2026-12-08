"""The four-way split and the manifest that proves it.

Set relations (from Implement.md section 3.2), which the checks enforce:

    train_pool = D_tr  (+)  D_val          D_val is carved out of the training pool
    D_probe    (subset of) D_tr            not an independent set
    D_test     disjoint from train_pool

Counts: ``train_pool`` 1800 (1000 NORMAL + 4x200), ``D_tr`` 1440 (800 + 4x160),
``D_val`` 360 (200 + 4x40), ``D_probe`` 480, ``D_test`` 972.

The shipped splits carry no ``sample_id``, so identity is a hash of the window start
and the rendered trace block (see ``knowledge.eg_lite.sample_id_for``). One window
start occurs twice in the training pool and the hash separates the two rows.

Stratification is by ``NORMAL`` + the four anomaly types. Allocation uses the largest
remainder method and a fixed seed over the sorted ids, so re-running reproduces the
same split byte for byte.

    python -m library.split --out results/lib/r0/split_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ANOMALY_TYPES = ("CPU", "MEMORY", "NETWORK", "DISK")
STRATUM_NAMES = ("NORMAL",) + ANOMALY_TYPES

DEFAULT_SEED = 20261207
# Wall-clock sizes from Implement.md section 3.2. The counts are not budgets: they are
# what makes the 2-GPU and 4-GPU numbers comparable, so they never scale with profile.
EXPECTED_COUNTS = {
    "train_pool": 1800,
    "train": 1440,
    "val": 360,
    "probe": 480,
    "test": 972,
}
EXPECTED_BY_STRATUM = {
    "train_pool": {"NORMAL": 1000, "CPU": 200, "MEMORY": 200, "NETWORK": 200, "DISK": 200},
    "train": {"NORMAL": 800, "CPU": 160, "MEMORY": 160, "NETWORK": 160, "DISK": 160},
    "val": {"NORMAL": 200, "CPU": 40, "MEMORY": 40, "NETWORK": 40, "DISK": 40},
    "test": {"NORMAL": 857, "CPU": 29, "MEMORY": 29, "NETWORK": 29, "DISK": 28},
}


@dataclass
class SplitEntry:
    sample_id: str
    date: str
    anomaly_type: Optional[str]
    stratum: str
    split: str            # train | val | test
    in_probe: bool
    rollout_file: str = ""
    rollout_count: int = 0
    label_has_anomaly: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SplitManifest:
    seed: int
    entries: List[SplitEntry] = field(default_factory=list)
    counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    normal_weight: Optional[float] = None
    probe_allocation: Dict[str, int] = field(default_factory=dict)
    val_allocation: Dict[str, int] = field(default_factory=dict)
    sources: Dict[str, str] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    # -- lookups ------------------------------------------------------------
    def by_split(self, name: str) -> List[SplitEntry]:
        return [entry for entry in self.entries if entry.split == name]

    def probe_entries(self) -> List[SplitEntry]:
        return [entry for entry in self.entries if entry.in_probe and entry.split == "train"]

    def id_sets(self) -> Dict[str, set]:
        train_ids = {e.sample_id for e in self.entries if e.split == "train"}
        val_ids = {e.sample_id for e in self.entries if e.split == "val"}
        test_ids = {e.sample_id for e in self.entries if e.split == "test"}
        return {
            "train_pool": train_ids | val_ids,
            "train": train_ids,
            "probe": {e.sample_id for e in self.entries if e.in_probe and e.split == "train"},
            "val": val_ids,
            "test": test_ids,
            "train_minus_probe": train_ids
            - {e.sample_id for e in self.entries if e.in_probe and e.split == "train"},
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seed": self.seed,
            "counts": self.counts,
            "expected_counts": EXPECTED_COUNTS,
            "expected_by_stratum": EXPECTED_BY_STRATUM,
            "normal_weight": self.normal_weight,
            "probe_allocation": self.probe_allocation,
            "val_allocation": self.val_allocation,
            "sources": self.sources,
            "notes": self.notes,
            "entries": [entry.to_dict() for entry in self.entries],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "SplitManifest":
        return cls(
            seed=int(raw.get("seed") or DEFAULT_SEED),
            entries=[SplitEntry(**entry) for entry in raw.get("entries") or []],
            counts=raw.get("counts") or {},
            normal_weight=raw.get("normal_weight"),
            probe_allocation=raw.get("probe_allocation") or {},
            val_allocation=raw.get("val_allocation") or {},
            sources=raw.get("sources") or {},
            notes=list(raw.get("notes") or []),
        )

    def save(self, path: pathlib.Path) -> pathlib.Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, path: pathlib.Path) -> "SplitManifest":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def stratum_of(label: Mapping[str, Any]) -> str:
    if not label.get("has_anomaly"):
        return "NORMAL"
    value = str(label.get("anomaly_type") or "").strip().upper()
    return value if value in ANOMALY_TYPES else "NORMAL"


def stable_sort_key(sample_id: str, seed: int) -> str:
    """Deterministic pseudo-random order that does not depend on file order."""
    return hashlib.sha1(f"{seed}:{sample_id}".encode("utf-8")).hexdigest()


def allocate(total: int, population: Mapping[str, int]) -> Dict[str, int]:
    """Largest-remainder allocation of ``total`` across strata."""
    overall = sum(population.values())
    if overall <= 0:
        return {name: 0 for name in population}
    exact = {name: total * count / overall for name, count in population.items()}
    floors = {name: int(value) for name, value in exact.items()}
    remainder = total - sum(floors.values())
    order = sorted(
        exact,
        key=lambda name: (-(exact[name] - floors[name]), STRATUM_NAMES.index(name)
                          if name in STRATUM_NAMES else 99),
    )
    for name in order[:remainder]:
        floors[name] += 1
    for name in floors:
        floors[name] = min(floors[name], population[name])
    return floors


def build_manifest(
    train_records: Sequence[Mapping[str, Any]],
    test_records: Sequence[Mapping[str, Any]],
    train_size: int = EXPECTED_COUNTS["train"],
    val_size: int = EXPECTED_COUNTS["val"],
    probe_size: int = EXPECTED_COUNTS["probe"],
    seed: int = DEFAULT_SEED,
    rollout_files: Optional[Sequence[pathlib.Path]] = None,
    sources: Optional[Mapping[str, str]] = None,
) -> SplitManifest:
    """Carve D_val out of the training pool, then draw D_probe from D_tr."""
    from knowledge.eg_lite import sample_id_for

    pool: List[Tuple[str, Mapping[str, Any], str]] = []
    seen: Dict[str, int] = Counter()
    for record in train_records:
        sample_id = sample_id_for(record)
        seen[sample_id] += 1
        if seen[sample_id] > 1:
            # Same window start and same trace block would be a true duplicate; the
            # hash already separates the one colliding timestamp, so this is a bug.
            raise AssertionError(f"duplicate sample_id {sample_id!r} in the training pool")
        pool.append((sample_id, record, stratum_of(record.get("label") or {})))

    population = Counter(stratum for _, _, stratum in pool)
    val_allocation = allocate(val_size, population)

    ordered = sorted(pool, key=lambda item: stable_sort_key(item[0], seed))
    val_ids: set = set()
    taken: Dict[str, int] = Counter()
    for sample_id, record, stratum in ordered:
        if taken[stratum] >= val_allocation.get(stratum, 0):
            continue
        val_ids.add(sample_id)
        taken[stratum] += 1

    train_pool_ids = {sample_id for sample_id, _, _ in pool}
    train_ids = train_pool_ids - val_ids
    if len(train_ids) != train_size:
        raise AssertionError(
            f"train split came out with {len(train_ids)} rows, expected {train_size}"
        )

    train_strata = Counter(
        stratum for sample_id, _, stratum in pool if sample_id in train_ids
    )
    probe_allocation = allocate(probe_size, train_strata)
    probe_candidates = sorted(
        (item for item in pool if item[0] in train_ids),
        key=lambda item: stable_sort_key(item[0], seed + 1),
    )
    probe_ids: set = set()
    probe_taken: Dict[str, int] = Counter()
    for sample_id, record, stratum in probe_candidates:
        if probe_taken[stratum] >= probe_allocation.get(stratum, 0):
            continue
        probe_ids.add(sample_id)
        probe_taken[stratum] += 1

    rollouts = _scan_rollouts(rollout_files or [])

    entries: List[SplitEntry] = []
    for sample_id, record, stratum in pool:
        split = "val" if sample_id in val_ids else "train"
        label = record.get("label") or {}
        entries.append(
            SplitEntry(
                sample_id=sample_id,
                date=str(record.get("window_start") or "")[:10],
                anomaly_type=(str(label.get("anomaly_type")).upper() if label.get("has_anomaly") and label.get("anomaly_type") else None),
                stratum=stratum,
                split=split,
                in_probe=sample_id in probe_ids,
                label_has_anomaly=bool(label.get("has_anomaly")),
            )
        )
    for record in test_records:
        sample_id = sample_id_for(record)
        label = record.get("label") or {}
        stratum = stratum_of(label)
        entries.append(
            SplitEntry(
                sample_id=sample_id,
                date=str(record.get("window_start") or "")[:10],
                anomaly_type=(str(label.get("anomaly_type")).upper() if label.get("has_anomaly") and label.get("anomaly_type") else None),
                stratum=stratum,
                split="test",
                in_probe=False,
                label_has_anomaly=bool(label.get("has_anomaly")),
            )
        )

    for entry in entries:
        info = rollouts.get(entry.sample_id)
        if info:
            entry.rollout_file, entry.rollout_count = info

    counts = _counts(entries)
    test_positive = counts["test"].get("anomaly", 0)
    test_negative = counts["test"].get("normal", 0)
    normal_weight = (
        round(test_negative / test_positive, 6) if test_positive else None
    )

    manifest = SplitManifest(
        seed=seed,
        entries=entries,
        counts=counts,
        normal_weight=normal_weight,
        probe_allocation=dict(probe_allocation),
        val_allocation=dict(val_allocation),
        sources=dict(sources or {}),
        notes=[
            "sample_id = hash(window_start, rendered traces) because the shipped splits "
            "carry no id field",
            "normal_weight w = n_neg / n_pos on D_test; the only w in the whole phase",
        ],
    )
    return manifest


def _counts(entries: Sequence[SplitEntry]) -> Dict[str, Dict[str, int]]:
    counts: Dict[str, Dict[str, int]] = {}
    groups: Dict[str, List[SplitEntry]] = defaultdict(list)
    for entry in entries:
        groups[entry.split].append(entry)
    pool = groups.get("train", []) + groups.get("val", [])
    groups["train_pool"] = pool
    groups["probe"] = [entry for entry in groups.get("train", []) if entry.in_probe]
    for name, group in groups.items():
        counts[name] = {
            "rows": len(group),
            "anomaly": sum(1 for entry in group if entry.label_has_anomaly),
            "normal": sum(1 for entry in group if not entry.label_has_anomaly),
        }
        for stratum in STRATUM_NAMES:
            counts[name][stratum] = sum(1 for entry in group if entry.stratum == stratum)
    return counts


def _scan_rollouts(paths: Sequence[pathlib.Path]) -> Dict[str, Tuple[str, int]]:
    """Map window start -> (rollout files, total rationale count).

    The discovery-work files carry no id field either, so the join is by the window
    start embedded in the rendered prompt. The manifest validator re-checks that this
    is unambiguous: one start must not point at two different rollout files.
    """
    counts: Dict[str, int] = Counter()
    files: Dict[str, set] = defaultdict(set)
    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                start = _prompt_window_start(record.get("input") or "")
                if not start:
                    continue
                counts[start] += len(record.get("rationale_candidates") or [])
                files[start].add(str(path))
    return {
        start: ("|".join(sorted(files[start])), count)
        for start, count in counts.items()
    }


def _prompt_window_start(prompt: str) -> Optional[str]:
    import re

    match = re.search(r"- start: (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)", prompt)
    return match.group(1) if match else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="aiops2022")
    parser.add_argument("--variant", default="pos1_neg6")
    parser.add_argument("--train-evidence", default=None)
    parser.add_argument("--test-evidence", default=None)
    parser.add_argument("--rollouts", action="append", default=[],
                        help="discovery-work jsonl to attach rollout counts")
    parser.add_argument("--out", default="results/lib/r0/split_manifest.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    train_path = pathlib.Path(args.train_evidence) if args.train_evidence else (
        pathlib.Path("dataset/data/context_evidence") / f"{args.dataset}_sampled"
        / args.variant / f"{args.dataset}_trace_evidence_sample_2000_train.jsonl"
    )
    test_path = pathlib.Path(args.test_evidence) if args.test_evidence else (
        pathlib.Path("dataset/data/context_evidence") / f"{args.dataset}_sampled"
        / args.variant / f"{args.dataset}_trace_evidence_sample_1000_test.jsonl"
    )
    train_records = _read(train_path, "train")
    test_records = _read(test_path, "test")

    manifest = build_manifest(
        train_records,
        test_records,
        seed=args.seed,
        rollout_files=[pathlib.Path(path) for path in args.rollouts],
        sources={"train_evidence": str(train_path), "test_evidence": str(test_path)},
    )
    out = manifest.save(pathlib.Path(args.out))
    print(f"[split] wrote {out}")
    for name in ("train_pool", "train", "probe", "val", "test"):
        counts = manifest.counts.get(name, {})
        print(
            f"[split] {name:11s} rows={counts.get('rows', 0):5d} "
            f"anomaly={counts.get('anomaly', 0):4d} normal={counts.get('normal', 0):5d}"
        )
    print(f"[split] normal_weight w={manifest.normal_weight}")
    return 0


def _read(path: pathlib.Path, split: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("split") and record["split"] != split:
                continue
            records.append(record)
    return records


if __name__ == "__main__":
    sys.exit(main())
