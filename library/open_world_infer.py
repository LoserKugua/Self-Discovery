"""Batch generation for prompt files: load the model once, answer many experiment arms.

    python -m library.open_world_infer --model LLMs/Qwen3.5-9B DIR_OR_FILE [...]

Each input ``<name>.in.jsonl`` holds rows ``{"id", "user"}`` with the optional keys
``system``, ``prefill`` (start of the answer), ``thinking`` (bool), ``max_tokens``, ``n``,
``temperature`` and ``logprobs`` (top-k of the first generated token). The answers go to
``<name>.<tag>.out.jsonl``; a file whose answers exist is skipped.
Answers are saved per chunk in ``.partial``; exit status 75 asks for a restart from there.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import threading
import time
from typing import Any, Dict, List

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def out_path(path: pathlib.Path, tag: str) -> pathlib.Path:
    return path.with_name(path.name[: -len(".in.jsonl")] + f".{tag}.out.jsonl")


def pending_inputs(sources: List[str], tag: str) -> List[pathlib.Path]:
    files: List[pathlib.Path] = []
    for source in map(pathlib.Path, sources):
        files += sorted(source.rglob("*.in.jsonl")) if source.is_dir() else [source]
    return [f for f in files if not out_path(f, tag).exists()]


def answer_line(row: Dict[str, Any], output: Any) -> str:
    first = output.outputs[0].logprobs
    top = {item.decoded_token: round(item.logprob, 4)
           for item in first[0].values()} if first else None
    return json.dumps({
        "id": row["id"],
        "texts": [str(row.get("prefill") or "") + o.text for o in output.outputs],
        "finish": [o.finish_reason for o in output.outputs],
        "prompt_tokens": len(output.prompt_token_ids),
        "output_tokens": sum(len(o.token_ids) for o in output.outputs),
        "first_logprobs": top,
    }, ensure_ascii=False)


STALLED = 75        # exit status that asks the caller to start again


class Watchdog:
    """Ends the process tree when no chunk finishes in time.

    The engine can spin for ever between two batches without an error. Finished chunks are on
    disk, so a restart continues behind them.
    """

    def __init__(self, seconds: float) -> None:
        self.seconds, self.deadline = seconds, None
        threading.Thread(target=self._watch, daemon=True).start()

    def feed(self) -> None:
        self.deadline = time.monotonic() + self.seconds

    def _watch(self) -> None:
        import psutil

        while True:
            time.sleep(5)
            if self.deadline is not None and time.monotonic() > self.deadline:
                print(f"[infer] no chunk finished in {self.seconds:.0f}s, restart needed",
                      flush=True)
                for child in psutil.Process().children(recursive=True):
                    child.kill()
                os._exit(STALLED)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", nargs="+")
    parser.add_argument("--model", default="LLMs/Qwen3.5-9B")
    parser.add_argument("--tag", default="base", help="name of the model in the output file")
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--chunk", type=int, default=200, help="rows between two saves")
    parser.add_argument("--stall-seconds", type=float, default=900)
    parser.add_argument("--max-num-seqs", type=int, default=96)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="rows per file (dry run, no output)")
    args = parser.parse_args()

    files = pending_inputs(args.sources, args.tag)
    if not files:
        print("[infer] nothing to do")
        return 0
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = LLM(model=args.model, trust_remote_code=True, max_model_len=args.max_model_len,
              max_num_seqs=args.max_num_seqs, gpu_memory_utilization=0.92, dtype="bfloat16",
              seed=args.seed)
    watchdog = Watchdog(args.stall_seconds)
    for path in files:
        rows: List[Dict[str, Any]] = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if args.limit:
            rows = rows[: args.limit]
        target = out_path(path, args.tag)
        partial = target.with_name(target.name + ".partial")
        done = []
        if partial.exists() and not args.limit:
            # Only whole lines that match the request order count as finished.
            for row, line in zip(rows, partial.read_text(encoding="utf-8").split("\n")[:-1]):
                if json.loads(line)["id"] != row["id"]:
                    break
                done.append(line)
        rows = rows[len(done):]
        prompts, params = [], []
        for row in rows:
            messages = [{"role": "user", "content": row["user"]}]
            if row.get("system"):
                messages.insert(0, {"role": "system", "content": row["system"]})
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=bool(row.get("thinking")))
            ids = tokenizer(text + str(row.get("prefill") or ""),
                            add_special_tokens=False)["input_ids"]
            max_tokens = int(row.get("max_tokens") or 1024)
            if len(ids) + max_tokens > args.max_model_len:
                raise SystemExit(f"[infer] {path.name} {row['id']}: {len(ids)} prompt tokens "
                                 f"+ {max_tokens} exceed --max-model-len {args.max_model_len}")
            prompts.append({"prompt_token_ids": ids})
            params.append(SamplingParams(
                max_tokens=max_tokens, temperature=float(row.get("temperature") or 0.0),
                n=int(row.get("n") or 1), seed=args.seed, logprobs=row.get("logprobs")))
        started = time.monotonic()
        lines = list(done)
        for first_row in range(0, len(rows), args.chunk):
            part = slice(first_row, first_row + args.chunk)
            watchdog.feed()
            outputs = llm.generate(prompts[part], params[part], use_tqdm=False)
            lines += [answer_line(row, output) for row, output in zip(rows[part], outputs)]
            if not args.limit:
                staged = partial.with_name(partial.name + ".tmp")
                staged.write_text("\n".join(lines) + "\n", encoding="utf-8")
                staged.rename(partial)
        watchdog.feed()
        elapsed = time.monotonic() - started
        print(f"[infer] {path.name}: {len(rows)} rows in {elapsed:.0f}s", flush=True)
        if args.limit:
            print("\n".join(lines[:2]))
            continue
        if not rows and not done:
            partial.write_text("", encoding="utf-8")
        partial.rename(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
