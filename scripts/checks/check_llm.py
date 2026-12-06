#!/usr/bin/env python
"""One-shot vLLM / embedding self-check (replaces the earlier heredocs).

Usage:

        python scripts/checks/check_llm.py                       # only dataset_llm_path from config
    python scripts/checks/check_llm.py --model LLMs/Qwen3.5-9B
        python scripts/checks/check_llm.py --all                 # 9B + 122B + Embedding; missing ones are SKIPped
    python scripts/checks/check_llm.py --all --gpus 0,1
    python scripts/checks/check_llm.py --model LLMs/Qwen3.5-122B-A10B-FP8 --timeout 3600

Verifies:
    1. torch / CUDA / GPU capability (Blackwell needs sm_120 + CUDA >= 12.8)
    2. per-model context budget (prevents 262144 from blowing up VRAM)
    3. vLLM can start with TP and actually generates tokens
    4. the embedding model can encode

Exit code: 0 = no FAIL (SKIP allowed), 1 = at least one FAIL.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
os.chdir(REPO_ROOT)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CONFIG_PATH = pathlib.Path("config/datagen_config.yaml")

PASS, SKIP, FAIL = "pass", "skip", "fail"
LABEL = {PASS: "PASS", SKIP: "SKIP", FAIL: "FAIL"}

# models checked by --all
ALL_MODELS = [
    ("LLMs/Qwen3.5-9B", "llm"),
    ("LLMs/Qwen3.5-122B-A10B-FP8", "llm"),
    ("LLMs/Qwen3-Embedding-8B", "embedding"),
]


def load_config() -> dict:
    import yaml

    if not CONFIG_PATH.is_file():
        return {}
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}


def check_model_files(model_path: str) -> list[str]:
    """Return a list of files a vLLM-loadable checkpoint is missing.

    Catches the "downloaded only the safetensors" case, which shows up as
        OSError: Can't load image processor for '...'. ...
        make sure '...' contains a preprocessor_config.json
    """
    directory = pathlib.Path(model_path)
    missing: list[str] = []

    config_file = directory / "config.json"
    if not config_file.is_file():
        return ["config.json"]

    weights = sorted(directory.glob("*.safetensors")) + sorted(directory.glob("*.bin"))
    index_file = directory / "model.safetensors.index.json"
    if index_file.is_file():
        try:
            index = json.loads(index_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            missing.append("model.safetensors.index.json (unparseable)")
            index = {}
        for shard in sorted(set((index.get("weight_map") or {}).values())):
            if not (directory / shard).is_file():
                missing.append(f"{shard} (listed in the index but missing)")
    if not weights and not index_file.is_file():
        missing.append("weights (*.safetensors)")

    try:
        config = json.loads(config_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        config = {}
    is_multimodal = any(
        key in config
        for key in ("vision_config", "image_token_id", "mm_vision_tower", "video_config")
    )
    if is_multimodal and not (directory / "preprocessor_config.json").is_file():
        missing.append(
            "preprocessor_config.json (required by multimodal checkpoints; vLLM needs it for the image token budget)"
        )

    if not (directory / "tokenizer_config.json").is_file() and not (
        directory / "tokenizer.json"
    ).is_file():
        missing.append("tokenizer_config.json / tokenizer.json")

    return missing


def check_torch() -> bool:
    print("=== [1] torch / CUDA ===")
    try:
        import torch
    except ImportError:
        print("  [FAIL] no torch in this env; run: bash scripts/setup/install_deps.sh")
        return False

    print(
        f"  torch {torch.__version__}  cuda {torch.version.cuda}  "
        f"gpus {torch.cuda.device_count()}"
    )
    if not torch.cuda.is_available():
        print("  [FAIL] torch.cuda.is_available() is False: driver or container does not expose GPUs")
        return False

    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        print(
            f"  gpu{idx}: {props.name}  {props.total_memory / 2**30:.0f}GiB  "
            f"sm_{props.major}{props.minor}"
        )
        cuda_tag = str(torch.version.cuda)
        if props.major >= 12 and "12.8" not in cuda_tag and "13." not in cuda_tag:
            print(f"  [WARN] Blackwell needs a torch wheel built with CUDA>=12.8, current {cuda_tag}")
            print(
                "         install: pip install --only-binary=:all: --force-reinstall "
                "torch torchvision --index-url https://download.pytorch.org/whl/cu128"
            )
    return True


def check_llm(
    model_path: str,
    gpus_per_model: int,
    timeout: float,
    prompt: str,
    required: bool,
) -> str:
    print(f"\n=== [LLM] {model_path} ===")
    if not pathlib.Path(model_path).is_dir():
        print(f"  [{'FAIL' if required else 'SKIP'}] directory not found: {model_path}")
        return FAIL if required else SKIP

    missing = check_model_files(model_path)
    if missing:
        print(f"  [{'FAIL' if required else 'SKIP'}] model directory incomplete, {len(missing)} file(s) missing:")
        for item in missing:
            print(f"        - {item}")
        print("     fix: re-run the download command (ModelScope resumes and fills missing files)")
        return FAIL if required else SKIP

    from utils.llm_utils import (
        GPU_MEMORY_UTILIZATION,
        LLM_DTYPE,
        LLMClient,
        resolve_llm_limits,
    )

    max_model_len, max_new = resolve_llm_limits(model_path)
    print(f"  context: max_model_len={max_model_len} max_generation_tokens={max_new}")
    print(
        f"  dtype={LLM_DTYPE} gpu_memory_utilization={GPU_MEMORY_UTILIZATION} "
        f"gpus_per_model={gpus_per_model}"
    )
    if max_model_len > 131072:
        print("  [WARN] max_model_len too large; the KV cache will not fit. Edit config/llm_context_limits.yaml")

    started = time.time()
    client = None
    try:
        client = LLMClient(
            model_path=model_path, engine="vllm", gpus_per_model=gpus_per_model
        )
        client.wait_for_ready(timeout=timeout)
        print(f"  loaded in {time.time() - started:.0f}s, generating...")
        outputs = client.llm_batch_generate([prompt], show_progress=False)
        print(f"  output: {outputs}")
        if not outputs or not str(outputs[0]).strip():
            print("  [FAIL] empty output")
            return FAIL
        print(f"  [ OK ] passed in {time.time() - started:.0f}s")
        return PASS
    except Exception as exc:  # noqa: BLE001
        print(f"  [FAIL] {type(exc).__name__}: {exc}")
        print("  common causes:")
        print("    * KV cache does not fit    -> lower max_model_len for this model")
        print("    * attention kernel issue   -> export VLLM_ATTENTION_BACKEND=FLASHINFER")
        print("      or set enforce_eager: true in config/datagen_config.yaml")
        print("    * custom all-reduce crash (log shows custom_all_reduce.cuh)")
        print("      -> disable_custom_all_reduce: true in config/datagen_config.yaml")
        print("    * VRAM taken by another process -> nvidia-smi")
        return FAIL
    finally:
        if client is not None:
            try:
                client.kill()
            except Exception:  # noqa: BLE001
                pass


def check_embedding(model_path: str, required: bool) -> str:
    print(f"\n=== [EMBEDDING] {model_path} ===")
    if not pathlib.Path(model_path).is_dir():
        print(f"  [{'FAIL' if required else 'SKIP'}] directory not found: {model_path}")
        return FAIL if required else SKIP

    missing = check_model_files(model_path)
    if missing:
        print(f"  [{'FAIL' if required else 'SKIP'}] model directory incomplete, {len(missing)} file(s) missing:")
        for item in missing:
            print(f"        - {item}")
        return FAIL if required else SKIP

    try:
        from models.build_ad_llm_self_discovery_dataset import RationaleEmbedder

        embedder = RationaleEmbedder(model_path=model_path, max_length=8192)
        try:
            vectors = embedder.encode(
                ["cpu spike precedes the latency increase"], batch_size=1
            )
            print(f"  embedding shape: {tuple(vectors.shape)}")
            if vectors.size == 0:
                print("  [FAIL] empty vector")
                return FAIL
        finally:
            embedder.close()
        print("  [ OK ] passed")
        return PASS
    except Exception as exc:  # noqa: BLE001
        print(f"  [FAIL] {type(exc).__name__}: {exc}")
        return FAIL


def main() -> int:
    parser = argparse.ArgumentParser(description="vLLM / embedding self-check")
    parser.add_argument("--model", default=None, help="model directory to check")
    parser.add_argument("--all", action="store_true", help="check 9B + 122B + Embedding")
    parser.add_argument("--gpus", default=None, help="e.g. 0,1; defaults to gpu_ids from config")
    parser.add_argument(
        "--gpus-per-model", type=int, default=None, help="defaults to gpu_per_model from config"
    )
    parser.add_argument("--timeout", type=float, default=1800.0, help="seconds to wait for model loading")
    parser.add_argument("--prompt", default="Reply with exactly: OK")
    args = parser.parse_args()

    config = load_config()
    gpus = args.gpus or ",".join(str(g) for g in config.get("gpu_ids", [0, 1]))
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus
    gpus_per_model = args.gpus_per_model or int(config.get("gpu_per_model", 2))

    print(f"repo: {REPO_ROOT}")
    print(f"CUDA_VISIBLE_DEVICES={gpus}  gpus_per_model={gpus_per_model}")
    print(f"dataset_llm_path={config.get('dataset_llm_path')}")

    if not check_torch():
        return 1

    if args.all:
        targets, required = ALL_MODELS, False
    elif args.model:
        kind = "embedding" if "embedding" in args.model.lower() else "llm"
        targets, required = [(args.model, kind)], True
    else:
        default_model = config.get("dataset_llm_path")
        if not default_model:
            print("no --model given and config has no dataset_llm_path")
            return 1
        targets, required = [(default_model, "llm")], True

    results: list[tuple[str, str]] = []
    for model_path, kind in targets:
        status = (
            check_embedding(model_path, required)
            if kind == "embedding"
            else check_llm(model_path, gpus_per_model, args.timeout, args.prompt, required)
        )
        results.append((model_path, status))

    print("\n" + "=" * 60)
    print("summary")
    print("=" * 60)
    for model_path, status in results:
        print(f"  {LABEL[status]}  {model_path}")

    failed = [m for m, s in results if s == FAIL]
    skipped = [m for m, s in results if s == SKIP]
    if failed:
        print(f"\n{len(failed)} failed: {failed}")
        return 1
    if skipped:
        print(f"\nskipped {len(skipped)} model(s) that are not downloaded: {skipped}")
    print("\npassed. Next: bash scripts/pipeline/aiops2021_pipeline.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
