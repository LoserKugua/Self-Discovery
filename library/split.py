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
DATASET_ANOMALY_TYPES: Dict[str, Tuple[str, ...]] = {
    "aiops2022": ("CPU", "MEMORY", "NETWORK", "DISK"),
    "aiops2021": ("CPU", "MEMORY", "NETWORK", "DISK", "JVM"),
    # POD_FAILURE dropped (test 1vRest AUC 0.581; see docs/analysis/dataset_audit_and_b8_fix.md).
    "aiops2025": ("CPU", "MEMORY", "NETWORK", "DISK", "JVM", "CODE_ERROR", "PORT_MISCONFIG"),
    "nezha": ("CPU", "NETWORK", "CODE_ERROR"),
}

DEFAULT_SEED = 20261207
# Wall-clock sizes from Implement.md section 3.2. The counts are not budgets: they are
# what keeps the budget comparison valid, so it never scales with the profile.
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
EXPECTED_COUNTS_BY_DATASET: Dict[str, Dict[str, int]] = {
    "aiops2022": EXPECTED_COUNTS,
    "aiops2021": {
        "train_pool": 2000,
        "train": 1600,
        "val": 400,
        "probe": 480,
        "test": 1000,
    },
    "aiops2025": {
        "train_pool": 1875,
        "train": 1500,
        "val": 375,
        "probe": 480,
        "test": 982,
    },
    "nezha": {
        "train_pool": 2000,
        "train": 1600,
        "val": 400,
        "probe": 480,
        "test": 1000,
    },
}
EXPECTED_BY_STRATUM_BY_DATASET: Dict[str, Dict[str, Dict[str, int]]] = {
    "aiops2022": EXPECTED_BY_STRATUM,
    "aiops2021": {
        "train_pool": {"NORMAL": 1000, "CPU": 200, "MEMORY": 200, "NETWORK": 200, "DISK": 200, "JVM": 200},
        "train": {"NORMAL": 800, "CPU": 160, "MEMORY": 160, "NETWORK": 160, "DISK": 160, "JVM": 160},
        "val": {"NORMAL": 200, "CPU": 40, "MEMORY": 40, "NETWORK": 40, "DISK": 40, "JVM": 40},
        "test": {"NORMAL": 857, "CPU": 29, "MEMORY": 29, "NETWORK": 29, "DISK": 28, "JVM": 28},
    },
    "aiops2025": {
        "train_pool": {
            "NORMAL": 1000, "CPU": 125, "MEMORY": 125, "NETWORK": 125,
            "DISK": 125, "JVM": 125, "CODE_ERROR": 125, "PORT_MISCONFIG": 125,
        },
        "train": {
            "NORMAL": 800, "CPU": 100, "MEMORY": 100, "NETWORK": 100,
            "DISK": 100, "JVM": 100, "CODE_ERROR": 100, "PORT_MISCONFIG": 100,
        },
        "val": {
            "NORMAL": 200, "CPU": 25, "MEMORY": 25, "NETWORK": 25,
            "DISK": 25, "JVM": 25, "CODE_ERROR": 25, "PORT_MISCONFIG": 25,
        },
        "test": {
            "NORMAL": 857, "CPU": 18, "MEMORY": 18, "NETWORK": 18,
            "DISK": 18, "JVM": 17, "CODE_ERROR": 18, "PORT_MISCONFIG": 18,
        },
    },
    "nezha": {
        "train_pool": {"NORMAL": 1000, "CPU": 334, "NETWORK": 333, "CODE_ERROR": 333},
        "train": {"NORMAL": 800, "CPU": 267, "NETWORK": 266, "CODE_ERROR": 267},
        "val": {"NORMAL": 200, "CPU": 67, "NETWORK": 67, "CODE_ERROR": 66},
        "test": {"NORMAL": 857, "CPU": 48, "NETWORK": 48, "CODE_ERROR": 47},
    },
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
    # Cross-fit fold inside D_tr (0 or 1; -1 for D_val/D_test). Cross-fitting is how the
    # targets use all 1440 D_tr rows while keeping [Select] out-of-sample: fold 0 is
    # routed by the model fitted on fold 1 and vice versa. See docs/improvements.md
    # IMP-016.
    crossfit_fold: int = -1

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
    crossfit: Dict[str, Any] = field(default_factory=dict)
    sources: Dict[str, str] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    dataset: str = "aiops2022"
    anomaly_types: List[str] = field(default_factory=lambda: list(ANOMALY_TYPES))

    # -- lookups ------------------------------------------------------------
    def by_split(self, name: str) -> List[SplitEntry]:
        return [entry for entry in self.entries if entry.split == name]

    def probe_entries(self) -> List[SplitEntry]:
        return [entry for entry in self.entries if entry.in_probe and entry.split == "train"]

    def crossfit_entries(self, fold: int) -> List[SplitEntry]:
        return [
            entry
            for entry in self.entries
            if entry.split == "train" and entry.crossfit_fold == fold
        ]

    def crossfit_fold_of(self, sample_id: str) -> int:
        for entry in self.entries:
            if entry.sample_id == sample_id and entry.split == "train":
                return entry.crossfit_fold
        return -1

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
        exp_counts = EXPECTED_COUNTS_BY_DATASET.get(self.dataset, EXPECTED_COUNTS)
        exp_strata = EXPECTED_BY_STRATUM_BY_DATASET.get(self.dataset, EXPECTED_BY_STRATUM)
        return {
            "dataset": self.dataset,
            "anomaly_types": list(self.anomaly_types or DATASET_ANOMALY_TYPES.get(self.dataset, ANOMALY_TYPES)),
            "seed": self.seed,
            "counts": self.counts,
            "expected_counts": exp_counts,
            "expected_by_stratum": exp_strata,
            "normal_weight": self.normal_weight,
            "probe_allocation": self.probe_allocation,
            "val_allocation": self.val_allocation,
            "crossfit": self.crossfit,
            "sources": self.sources,
            "notes": self.notes,
            "entries": [entry.to_dict() for entry in self.entries],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "SplitManifest":
        entries = [SplitEntry(**entry) for entry in raw.get("entries") or []]
        seed = int(raw.get("seed") or DEFAULT_SEED)
        crossfit = raw.get("crossfit") or {}
        if not crossfit or all(
            entry.crossfit_fold < 0 for entry in entries if entry.split == "train"
        ):
            crossfit = assign_crossfit_folds(entries, seed)
        dataset = str(raw.get("dataset") or "aiops2022")
        if dataset == "aiops2022":
            obs = {
                str(e.stratum or "").upper() for e in entries
            } | {
                str(e.anomaly_type or "").upper() for e in entries if e.anomaly_type
            }
            if "PORT_MISCONFIG" in obs or ("CODE_ERROR" in obs and bool({"MEMORY", "DISK", "JVM"} & obs)):
                dataset = "aiops2025"
            elif "CODE_ERROR" in obs:
                dataset = "nezha"
            elif "JVM" in obs:
                dataset = "aiops2021"
        atypes = list(
            raw.get("anomaly_types")
            or DATASET_ANOMALY_TYPES.get(dataset, ANOMALY_TYPES)
        )
        return cls(
            seed=seed,
            entries=entries,
            counts=raw.get("counts") or {},
            normal_weight=raw.get("normal_weight"),
            probe_allocation=raw.get("probe_allocation") or {},
            val_allocation=raw.get("val_allocation") or {},
            crossfit=crossfit,
            sources=raw.get("sources") or {},
            notes=list(raw.get("notes") or []),
            dataset=dataset,
            anomaly_types=atypes,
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


def stratum_of(
    label: Mapping[str, Any],
    anomaly_types: Sequence[str] = ANOMALY_TYPES,
) -> str:
    if not label.get("has_anomaly"):
        return "NORMAL"
    value = str(label.get("anomaly_type") or "").strip().upper()
    return value if value in anomaly_types else "NORMAL"


def stable_sort_key(sample_id: str, seed: int) -> str:
    """Deterministic pseudo-random order that does not depend on file order."""
    return hashlib.sha1(f"{seed}:{sample_id}".encode("utf-8")).hexdigest()


def allocate(
    total: int,
    population: Mapping[str, int],
    stratum_names: Sequence[str] = STRATUM_NAMES,
) -> Dict[str, int]:
    """Largest-remainder allocation of ``total`` across strata."""
    overall = sum(population.values())
    if overall <= 0:
        return {name: 0 for name in population}
    exact = {name: total * count / overall for name, count in population.items()}
    floors = {name: int(value) for name, value in exact.items()}
    remainder = total - sum(floors.values())
    order = sorted(
        exact,
        key=lambda name: (-(exact[name] - floors[name]), stratum_names.index(name)
                          if name in stratum_names else 99),
    )
    for name in order[:remainder]:
        floors[name] += 1
    for name in floors:
        floors[name] = min(floors[name], population[name])
    return floors


def build_manifest(
    train_records: Sequence[Mapping[str, Any]],
    test_records: Sequence[Mapping[str, Any]],
    train_size: Optional[int] = None,
    val_size: Optional[int] = None,
    probe_size: Optional[int] = None,
    seed: int = DEFAULT_SEED,
    rollout_files: Optional[Sequence[pathlib.Path]] = None,
    sources: Optional[Mapping[str, str]] = None,
    dataset: str = "aiops2022",
) -> SplitManifest:
    """Carve D_val out of the training pool, then draw D_probe from D_tr."""
    from knowledge.eg_lite import sample_id_for

    atypes = DATASET_ANOMALY_TYPES.get(dataset, ANOMALY_TYPES)
    strata = ("NORMAL",) + tuple(atypes)
    exp = EXPECTED_COUNTS_BY_DATASET.get(dataset, EXPECTED_COUNTS)
    train_size = int(exp["train"] if train_size is None else train_size)
    val_size = int(exp["val"] if val_size is None else val_size)
    probe_size = int(exp["probe"] if probe_size is None else probe_size)

    pool: List[Tuple[str, Mapping[str, Any], str]] = []
    seen: Dict[str, int] = Counter()
    for record in train_records:
        label = record.get("label") or {}
        if label.get("has_anomaly"):
            atype = str(label.get("anomaly_type") or "").strip().upper()
            if atype not in atypes:
                # Drop excluded classes (e.g., POD_FAILURE in aiops2025 7-class).
                continue
        sample_id = sample_id_for(record)
        seen[sample_id] += 1
        if seen[sample_id] > 1:
            # Same window start and same trace block would be a true duplicate; the
            # hash already separates the one colliding timestamp, so this is a bug.
            raise AssertionError(f"duplicate sample_id {sample_id!r} in the training pool")
        pool.append((sample_id, record, stratum_of(label, atypes)))

    population = Counter(stratum for _, _, stratum in pool)
    val_allocation = allocate(val_size, population, strata)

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
    probe_allocation = allocate(probe_size, train_strata, strata)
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
        label = record.get("label") or {}
        if label.get("has_anomaly"):
            atype = str(label.get("anomaly_type") or "").strip().upper()
            if atype not in atypes:
                continue
        sample_id = sample_id_for(record)
        stratum = stratum_of(label, atypes)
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

    counts = _counts(entries, strata)
    test_positive = counts["test"].get("anomaly", 0)
    test_negative = counts["test"].get("normal", 0)
    normal_weight = (
        round(test_negative / test_positive, 6) if test_positive else None
    )

    crossfit = assign_crossfit_folds(entries, seed)
    manifest = SplitManifest(
        seed=seed,
        entries=entries,
        counts=counts,
        normal_weight=normal_weight,
        probe_allocation=dict(probe_allocation),
        val_allocation=dict(val_allocation),
        crossfit=crossfit,
        sources=dict(sources or {}),
        notes=[
            "sample_id = hash(window_start, rendered traces) because the shipped splits "
            "carry no id field",
            "normal_weight w = n_neg / n_pos on D_test; the only w in the whole phase",
            "crossfit_fold splits D_tr in two stratified halves for the S4 targets",
        ],
        dataset=dataset,
        anomaly_types=list(atypes),
    )
    return manifest


def assign_crossfit_folds(
    entries: Sequence[SplitEntry], seed: int, folds: int = 2
) -> Dict[str, Any]:
    """Stratified two-fold assignment over D_tr, deterministic from ``seed``.

    The two folds are the cross-fit halves: one produces the coverage rows/targets, the
    other fits the router that routes it. Stratification keeps each fold's NORMAL/anomaly
    mix equal to the split's, so neither fold's router is trained on a different prior.
    """
    groups: Dict[str, List[SplitEntry]] = {}
    for entry in entries:
        if entry.split != "train":
            entry.crossfit_fold = -1
            continue
        groups.setdefault(entry.stratum, []).append(entry)
    counts: Dict[str, Dict[str, int]] = {}
    for stratum in sorted(groups):
        group = sorted(groups[stratum], key=lambda item: stable_sort_key(item.sample_id, seed))
        for index, entry in enumerate(group):
            entry.crossfit_fold = index % folds
        per_fold = {str(fold): 0 for fold in range(folds)}
        for entry in group:
            per_fold[str(entry.crossfit_fold)] += 1
        counts[stratum] = per_fold
    totals = {str(fold): 0 for fold in range(folds)}
    for entry in entries:
        if entry.split == "train" and entry.crossfit_fold >= 0:
            totals[str(entry.crossfit_fold)] += 1
    return {"folds": folds, "seed": seed, "by_stratum": counts, "by_fold": totals}


def _counts(
    entries: Sequence[SplitEntry],
    stratum_names: Sequence[str] = STRATUM_NAMES,
) -> Dict[str, Dict[str, int]]:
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
        for stratum in stratum_names:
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
        dataset=args.dataset,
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
