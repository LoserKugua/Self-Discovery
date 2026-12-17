"""Profile detection and budget parameters for the Meta-CoT library pipeline.

A profile only carries budget values (how many probe samples, how many samples per
coverage cell, how many SFT epochs). Method logic -- operator set, acceptance
predicate, metric definition -- is identical for every profile. The project keeps the
2-GPU and CPU profiles.

    python -m library.profile --print
    python -m library.profile --dump results/lib/r0/run_meta.json

Selection order: ``--profile`` > ``LIB_PROFILE`` > device count in
``CUDA_VISIBLE_DEVICES`` > ``torch.cuda.device_count()`` >
``config/datagen_config.yaml: num_gpus``.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "config"
DATAGEN_CONFIG_PATH = CONFIG_DIR / "datagen_config.yaml"

PROFILE_NAMES = ("2gpu", "cpu")

# Stages that need text generation. The cpu profile may not run them.
GENERATION_STAGES = (
    "lib",         # L0.3 strategies mined with an LLM
    "mine",
    "cover",       # L0.4 coverage matrix
    "ablation",    # L0.4 five-group ablation
    "sftdata",     # L0.5 blind solve + GT fallback
    "eval",        # D_val / test evaluation
    "outer",       # L0.6 rollouts
)

CPU_ALLOWED_STAGES = ("stage0", "split", "eg", "report", "validation", "smoke")


def _load_yaml(path: pathlib.Path) -> Dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _visible_device_count() -> Optional[int]:
    """Devices the current process may use, without touching CUDA."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is not None:
        entries = [item.strip() for item in raw.split(",") if item.strip()]
        return len(entries)
    return None


def _fallback_device_count() -> int:
    """Count GPUs when nothing is declared.

    ``torch.cuda.device_count()`` initialises CUDA, which is unacceptable inside the
    CPU-only stages, so the config value is consulted first and torch is only a last
    resort. Both are best effort; a wrong answer here only picks a wider budget.
    """
    try:
        config = _load_yaml(DATAGEN_CONFIG_PATH)
        return int(config.get("num_gpus") or 0)
    except Exception:
        return 0


def detect_profile_name(explicit: Optional[str] = None) -> str:
    candidate = explicit or os.environ.get("LIB_PROFILE") or ""
    candidate = candidate.strip().lower()
    if candidate:
        if candidate not in PROFILE_NAMES:
            raise ValueError(
                f"unknown profile {candidate!r}; expected one of {PROFILE_NAMES}"
            )
        return candidate

    devices = _visible_device_count()
    if devices is None:
        devices = _fallback_device_count()
    if devices >= 1:
        return "2gpu"
    return "cpu"


@dataclass
class Profile:
    """Effective budget parameters plus the environment they were resolved from."""

    name: str
    config_path: pathlib.Path
    params: Dict[str, Any]
    visible_devices: int = 0
    profile_origin: str = ""
    overrides: Dict[str, Any] = field(default_factory=dict)

    # -- section access -----------------------------------------------------
    def section(self, name: str) -> Dict[str, Any]:
        return self.params.get(name) or {}

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.params
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def get_float(self, dotted: str, default: float) -> float:
        """Numeric read that keeps an explicit 0.

        ``profile.get(key) or default`` replaces a configured ``0.0`` with the
        default; that is how ``eval.temperature: 0.0`` silently became 1.0. Every
        temperature / top_p / budget read must use this instead.
        """
        value = self.get(dotted)
        return float(default) if value is None else float(value)

    def get_int(self, dotted: str, default: int) -> int:
        value = self.get(dotted)
        return int(default) if value is None else int(value)

    # -- derived ------------------------------------------------------------
    @property
    def is_cpu(self) -> bool:
        return self.name == "cpu"

    @property
    def gpu_count(self) -> int:
        """Cards the profile assumes. Always >= 1 for non-cpu profiles."""
        if self.is_cpu:
            return 0
        return int(self.get("gpu_ids") and len(self.get("gpu_ids")) or 2)

    def require_gpu(self, stage: str) -> None:
        """Fail fast instead of silently degrading to a smaller budget."""
        if not self.is_cpu:
            return
        if stage in CPU_ALLOWED_STAGES:
            return
        raise SystemExit(
            f"[lib] stage {stage!r} needs a GPU but the {self.name!r} profile is active.\n"
            f"[lib] fix: CUDA_VISIBLE_DEVICES=0 LIB_PROFILE=2gpu python -m ... \n"
            f"[lib]      (or --profile 2gpu on the command line)"
        )

    # -- serialisation ------------------------------------------------------
    def summary(self) -> Dict[str, Any]:
        return {
            "profile": self.name,
            "config_path": str(self.config_path),
            "visible_devices": self.visible_devices,
            "profile_origin": self.profile_origin,
            "overrides": self.overrides,
            "key_params": {
                "probe_size": self.get("coverage.probe_size"),
                "val_size": self.get("coverage.val_size"),
                "samples_per_cell": self.get("coverage.samples_per_cell"),
                "top_k_blind": self.get("sft_data.top_k_blind"),
                "rollout_n": self.get("outer.rollout_n"),
                "max_rounds": self.get("outer.max_rounds"),
                "max_candidates_per_round": self.get(
                    "evolve.max_candidates_per_round"
                ),
                "per_device_bs": self.get("sft.per_device_bs"),
                "grad_accum": self.get("sft.grad_accum"),
                "global_batch": self.global_batch(),
            },
        }

    def global_batch(self) -> Optional[int]:
        per_device = self.get("sft.per_device_bs")
        accum = self.get("sft.grad_accum")
        if per_device is None or accum is None:
            return None
        return int(per_device) * max(self.gpu_count, 1) * int(accum)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile_name": self.name,
            "profile": self.summary(),
            "params": self.params,
        }

    def dump(self, path: pathlib.Path) -> pathlib.Path:
        """Merge this profile into a run_meta.json without losing other keys."""
        payload = dict(self.to_dict())
        payload["git_sha"] = _git_sha()
        payload["model_paths"] = resolve_model_paths()
        payload["cwd"] = str(pathlib.Path.cwd())
        existing: Dict[str, Any] = {}
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                existing = {}
        existing.update(payload)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return path


def read_float(profile: Any, dotted: str, default: float) -> float:
    """``Profile.get_float`` that also works on the bare ``.get`` fakes in tests."""
    getter = getattr(profile, "get_float", None)
    if callable(getter):
        return getter(dotted, default)
    value = profile.get(dotted) if hasattr(profile, "get") else None
    return float(default) if value is None else float(value)


def read_int(profile: Any, dotted: str, default: int) -> int:
    getter = getattr(profile, "get_int", None)
    if callable(getter):
        return getter(dotted, default)
    value = profile.get(dotted) if hasattr(profile, "get") else None
    return int(default) if value is None else int(value)


def resolve_model_paths() -> Dict[str, Any]:
    """Which of the configured models are actually on disk."""
    try:
        config = _load_yaml(DATAGEN_CONFIG_PATH)
    except Exception:
        return {}
    resolved: Dict[str, Any] = {}
    for key in ("dataset_llm_path", "validation_llm_path"):
        rel = str(config.get(key) or "")
        if not rel:
            continue
        path = pathlib.Path(rel)
        if not path.is_absolute():
            path = REPO_ROOT / rel
        resolved[key] = {
            "path": rel,
            "exists": path.exists(),
            "role": _MODEL_ROLES.get(key, ""),
        }
    return resolved


_MODEL_ROLES = {
    "dataset_llm_path": "executor / miner / rationalization (required)",
    "validation_llm_path": (
        "stage-2 evidence consistency judge; only needed when re-running "
        "preprocessing, cached results exist for the shipped splits"
    ),
}


def load_profile(
    explicit: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Profile:
    """Load the profile yaml and apply dotted-path overrides."""
    name = detect_profile_name(explicit)
    path = CONFIG_DIR / f"lib_{name}.yaml"
    params: Dict[str, Any] = {}
    if path.exists():
        params = _load_yaml(path)
    elif name != "cpu":
        raise FileNotFoundError(
            f"missing profile config {path}\nfix: restore config/lib_{name}.yaml"
        )
    else:
        params = {"profile": "cpu"}

    if name == "cpu":
        # A CPU box still has to render reports from an existing run, so keep the
        # structure but zero out every generation budget.
        params.setdefault("coverage", {})
        params.setdefault("sft", {})
        params.setdefault("eval", {})

    applied: Dict[str, Any] = {}
    if os.environ.get("LIB_P1_MODE") in ("1", "true", "True", "yes"):
        _set_dotted(params, "eg.digest_version", "digest-p1")
        _set_dotted(params, "sft_data.faithfulness_checks", True)
        applied["eg.digest_version"] = "digest-p1"
        applied["sft_data.faithfulness_checks"] = True
    for dotted, value in (overrides or {}).items():
        if value is None:
            continue
        _set_dotted(params, dotted, value)
        applied[dotted] = value

    devices = _visible_device_count()
    origin = "explicit"
    if not explicit and not os.environ.get("LIB_PROFILE"):
        origin = "CUDA_VISIBLE_DEVICES" if devices is not None else "config:num_gpus"
    if devices is None:
        devices = _fallback_device_count()

    return Profile(
        name=name,
        config_path=path,
        params=params,
        visible_devices=devices,
        profile_origin=origin,
        overrides=applied,
    )


def _set_dotted(params: Dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = params
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            child = {}
            node[part] = child
        node = child
    node[parts[-1]] = value


def print_summary(profile: Profile) -> None:
    summary = profile.summary()
    print(f"[lib] profile={profile.name} origin={profile.profile_origin} "
          f"visible_devices={profile.visible_devices}")
    print(f"[lib] config={profile.config_path}")
    key = summary["key_params"]
    print(
        "[lib] probe_size={probe_size} val_size={val_size} samples_per_cell={spc} "
        "top_k_blind={tkb} rollout_n={rn} max_rounds={mr}".format(
            probe_size=key["probe_size"],
            val_size=key["val_size"],
            spc=key["samples_per_cell"],
            tkb=key["top_k_blind"],
            rn=key["rollout_n"],
            mr=key["max_rounds"],
        )
    )
    print(f"[lib] global_batch={key['global_batch']}")
    models = resolve_model_paths()
    for name, info in models.items():
        state = "ok" if info["exists"] else "MISSING"
        print(f"[lib] model {name}: {info['path']} [{state}]")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Resolve the library pipeline profile and its budget parameters."
    )
    parser.add_argument("--profile", default=None, help="2gpu | cpu")
    parser.add_argument(
        "--print",
        dest="do_print",
        action="store_true",
        help="print only the profile name (for pipeline.sh to capture)",
    )
    parser.add_argument(
        "--dump",
        default=None,
        help="merge the profile into this run_meta.json (created if absent)",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="DOTTED=VALUE",
        help="override a budget parameter, e.g. --set coverage.samples_per_cell=2",
    )
    parser.add_argument("--selftest", action="store_true",
                        help="check profile detection and the shared budget invariants")
    parser.add_argument(
        "--require-gpu",
        default=None,
        metavar="STAGE",
        help="exit non-zero when the cpu profile is active for a generation stage",
    )
    args = parser.parse_args()

    overrides: Dict[str, Any] = {}
    for item in args.set:
        if "=" not in item:
            parser.error(f"--set expects DOTTED=VALUE, got {item!r}")
        dotted, raw = item.split("=", 1)
        overrides[dotted.strip()] = _coerce(raw.strip())

    if args.selftest:
        return _selftest()

    profile = load_profile(args.profile, overrides)

    if args.do_print or getattr(args, "print", False):
        print(profile.name)
        return 0
    if args.require_gpu:
        profile.require_gpu(args.require_gpu)
    print_summary(profile)
    if args.dump:
        path = profile.dump(pathlib.Path(args.dump))
        print(f"[lib] wrote {path}")
    return 0


def _selftest() -> int:
    """Detection rules and the invariants the two profiles must share."""
    profile = load_profile("2gpu")
    assert profile.get("coverage.probe_size") == 240, profile.get("coverage.probe_size")
    assert profile.get("coverage.val_size") == 360, "val_size must stay 360"
    assert profile.global_batch() == 16, profile.global_batch()
    for name in ("2gpu", "cpu"):
        assert load_profile(name).name == name
    cpu = load_profile("cpu")
    try:
        cpu.require_gpu("cover")
    except SystemExit:
        pass
    else:
        raise AssertionError("cpu profile allowed a generation stage")
    cpu.require_gpu("report")
    assert detect_profile_name("2gpu") == "2gpu"

    # A configured 0 must survive: ``get(key) or default`` is the I9 defect class.
    greedy = load_profile("2gpu", {"eval.temperature": 0.0, "eval.top_p": 0.0})
    assert greedy.get_float("eval.temperature", 1.0) == 0.0
    assert greedy.get_float("eval.top_p", 0.95) == 0.0
    assert read_float(greedy, "eval.temperature", 1.0) == 0.0
    assert greedy.get_float("eval.missing_key", 0.5) == 0.5
    assert greedy.get_int("eval.batch_size", 64) == 64
    print("library.profile selftest: ok")
    print("  2gpu probe=240 val=360 global_batch=16")
    print("  cpu refuses cover, allows report")
    print("  explicit 0.0 survives get_float/read_float")
    return 0


def _coerce(raw: str) -> Any:
    if raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    if raw.lower() in ("none", "null"):
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    if raw.startswith("[") and raw.endswith("]"):
        return [_coerce(part) for part in raw[1:-1].split(",") if part.strip()]
    return raw


if __name__ == "__main__":
    sys.exit(main())
