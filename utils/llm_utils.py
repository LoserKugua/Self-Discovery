# Copyright 2024 Tsinghua University and ByteDance.
#
# Licensed under the MIT License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://opensource.org/license/mit
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from transformers import AutoTokenizer
import multiprocessing
from queue import Empty
from tqdm import tqdm
import json
import yaml
import os
from loguru import logger
from json_repair import repair_json
import re
import numpy as np
import time
import traceback
from typing import *


# Config
DATAGEN_CONFIG = yaml.safe_load(open("config/datagen_config.yaml"))
MODEL_PATH = DATAGEN_CONFIG["dataset_llm_path"]  # Default generation/evaluation model
LLM_CONTEXT_LIMITS = yaml.safe_load(open("config/llm_context_limits.yaml"))
DEFAULT_LLM_LIMITS = LLM_CONTEXT_LIMITS.get("defaults", {})


def resolve_llm_limits(model_path: str) -> Tuple[int, int]:
    """Return ``(max_model_len, max_generation_tokens)`` for one model path.

    Limits are resolved per model instead of globally: a 122B validation model and a
    9B generation model must not share the same KV-cache budget, otherwise the larger
    model is started with more context than the GPU can hold and vLLM aborts at init.
    The basename of the path is used as the key, which is why the local model
    directory names must match ``config/llm_context_limits.yaml``.
    """
    model_name = os.path.basename(os.path.normpath(str(model_path)))
    merged = {
        **DEFAULT_LLM_LIMITS,
        **(LLM_CONTEXT_LIMITS.get("models", {}) or {}).get(model_name, {}),
    }
    if "max_model_len" not in merged:
        raise KeyError(
            f"No context limits configured for model {model_name!r}. "
            "Add an entry under config/llm_context_limits.yaml."
        )
    return (
        int(merged["max_model_len"]),
        int(merged.get("max_generation_tokens", 10000)),
    )


MODEL_NAME = os.path.basename(os.path.normpath(MODEL_PATH))
CTX_LENGTH, MAX_GENERATION_TOKENS = resolve_llm_limits(MODEL_PATH)
INPUT_TOKEN_MARGIN = int(DATAGEN_CONFIG.get("llm_input_token_margin", 512))
GPU_MEMORY_UTILIZATION = float(DATAGEN_CONFIG.get("gpu_memory_utilization", 0.95))
NUM_GPUS = DATAGEN_CONFIG["num_gpus"]  # Num of GPUs to use when explicit GPU ids are not provided
CONFIG_GPU_IDS = DATAGEN_CONFIG.get("gpu_ids")  # Optional exact GPU ids, e.g. [2, 3]
GPUS_PER_MODEL = DATAGEN_CONFIG["gpu_per_model"]  # Num of GPUs per model
BATCH_SIZE = int(DATAGEN_CONFIG.get("llm_batch_size", 128))
ENGINE = 'vllm'

# bfloat16 is the native dtype of the Qwen3 family. Forcing float16 here silently
# downgraded every worker (including FP8 checkpoints) and occasionally produced NaNs
# on long contexts, so the dtype is now configurable and defaults to bf16.
LLM_DTYPE = str(DATAGEN_CONFIG.get("llm_dtype", "bfloat16"))
ENFORCE_EAGER = bool(DATAGEN_CONFIG.get("enforce_eager", False))
# vLLM's custom all-reduce crashes during CUDA graph capture on sm_120 over PCIe
# ("custom_all_reduce.cuh:166 'invalid argument'"). NCCL is the safe fallback.
DISABLE_CUSTOM_ALL_REDUCE = str(
    DATAGEN_CONFIG.get("disable_custom_all_reduce", True)
).strip().lower() not in {"false", "0", "no", "off"}
# 0 disables the dead-worker watchdog (not recommended).
WORKER_STALL_TIMEOUT = int(DATAGEN_CONFIG.get("worker_stall_timeout_seconds", 1800))


def ensure_spawn_start_method() -> None:
    """Force ``spawn`` for every child process we create.

    ``fork`` copies the parent's already-initialised CUDA context into the child,
    after which *any* CUDA call there dies with::

        RuntimeError: Cannot re-initialize CUDA in forked subprocess.

    That is exactly what happens when a script touches ``torch.cuda`` (e.g. to
    print device names) and then creates an :class:`LLMClient`: vLLM's own
    tensor-parallel workers are forked from that poisoned context and fail at
    ``set_device_index``.

    ``spawn`` gives each child a clean interpreter, so CUDA is initialised
    exactly once per process. The cost is ~1-3s of extra startup per worker.
    """
    try:
        current = multiprocessing.get_start_method(allow_none=True)
    except Exception:  # noqa: BLE001
        current = None
    if current != "spawn":
        try:
            multiprocessing.set_start_method("spawn", force=True)
        except RuntimeError as exc:
            # Already used by a previous Manager/Process; nothing we can do here.
            logger.warning("[LLMClient] could not switch to spawn start method: {}", exc)
    # vLLM spawns its own TP workers; fork inside a CUDA-initialised process
    # triggers the same error one level deeper.
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


def worker_llama_cpp(input_queue, output_queue, gpu_id, batch_size, sample_n, finished_flag, ready_cnt, model_path=MODEL_PATH):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    try:
        from llama_cpp import Llama
        llm = Llama(
            model_path=model_path,
            n_gpu_layers=-1, # Uncomment to use GPU acceleration
            n_ctx=CTX_LENGTH, # Uncomment to increase the context window,
            chat_format='qwen'
        )
        print(f"[worker {gpu_id}] Initialization finished.")
        ready_cnt.value = ready_cnt.value + 1
        
        while not finished_flag.get():
            if input_queue.empty():
                time.sleep(1)
                continue

            batch_prompts = []
            batch_args = []
            for _ in range(batch_size):
                if not input_queue.empty():
                    try:
                        cur_items = input_queue.get_nowait()
                    except Exception as err:
                        break
                    batch_prompts.append(cur_items[0])
                    batch_args.append(cur_items[1:])
                else:
                    break
            
            if batch_prompts:
                batch_generates = []
                for prompt in batch_prompts:
                    logger.debug(f"[INPUT] {prompt}")
                    cur_generate = llm(
                        prompt, 
                        stop='<|im_end|>',
                        temperature=0.0,
                        top_k=10,
                        max_tokens=MAX_GENERATION_TOKENS
                    )
                    logger.debug(f"[OUTPUT] {cur_generate['choices'][0]['text']}")
                    batch_generates.append(cur_generate['choices'][0]['text'])
                for generate, args in zip(batch_generates, batch_args):
                    output_queue.put((generate, *args))
    except Exception as err:
        logger.error(f"[worker {gpu_id}] {err}")
        time.sleep(5)

def worker_vllm(input_queue, output_queue, gpu_id, batch_size, sample_n, finished_flag, ready_cnt, model_path=MODEL_PATH, ctx_length=None, max_generation_tokens=None, gpu_memory_utilization=None):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

    resolved_ctx, resolved_max_new = resolve_llm_limits(model_path)
    if ctx_length:
        resolved_ctx = int(ctx_length)
    if max_generation_tokens:
        resolved_max_new = int(max_generation_tokens)
    try:
        from vllm import LLM, SamplingParams
        default_sampling_params = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=resolved_max_new, stop_token_ids=[151643, 151645], stop=['<|endoftext|>', '<|im_end|>'], n=sample_n)
        print(
            f"[worker {gpu_id}] model={model_path} tp={len(gpu_id.split(','))} "
            f"max_model_len={resolved_ctx} max_new_tokens={resolved_max_new} "
            f"dtype={LLM_DTYPE} enforce_eager={ENFORCE_EAGER} "
            f"disable_custom_all_reduce={DISABLE_CUSTOM_ALL_REDUCE}"
        )
        llm = LLM(model=model_path, trust_remote_code=True, max_model_len=resolved_ctx, tensor_parallel_size=len(gpu_id.split(',')), gpu_memory_utilization=float(gpu_memory_utilization if gpu_memory_utilization is not None else GPU_MEMORY_UTILIZATION), dtype=LLM_DTYPE, enforce_eager=ENFORCE_EAGER, disable_custom_all_reduce=DISABLE_CUSTOM_ALL_REDUCE)
        print(f"[worker {gpu_id}] Initialization finished.")
        ready_cnt.value = ready_cnt.value + 1
        
        while not finished_flag.get():
            if input_queue.empty():
                time.sleep(1)
                continue

            batch_prompts = []
            batch_args = []

            sampling_params = default_sampling_params

            for _ in range(batch_size):
                if not input_queue.empty():
                    try:
                        cur_items = input_queue.get_nowait()
                    except Exception as err:
                        break
                    batch_prompts.append(cur_items[0])
                    batch_args.append(cur_items[1:])
                else:
                    break
            
            if batch_prompts:
                if type(batch_args[0][-1]) == SamplingParams:
                    sampling_params = batch_args[0][-1]
                    print(f"[worker {gpu_id}] Using custom sampling params: {sampling_params}")
                else:
                    sampling_params = default_sampling_params
                sample_n = sampling_params.n
                answers = llm.generate(batch_prompts, sampling_params, use_tqdm=False)
                if sample_n > 1:
                    answers = [i.outputs for i in answers]
                    answers = [[j.text for j in i] for i in answers]
                else:
                    answers = [i.outputs[0].text for i in answers]
                # debug
                # for ans in answers:
                #     print('------------------------------')
                #     print(ans)
                # print('==================================')
                # print(batch_prompts[0])
                # print('----------------------------------')
                # print(answers[0])
                for answer, args in zip(answers, batch_args):
                    output_queue.put((answer, *args))
    except Exception as err:
        logger.error(f"[worker {gpu_id}] {err}")
        traceback.print_exc()
        time.sleep(5)

def worker_vllm_ts(input_queue, output_queue, gpu_id, batch_size, sample_n, finished_flag, ready_cnt, model_path=MODEL_PATH, ctx_length=None, max_generation_tokens=None):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

    resolved_ctx, resolved_max_new = resolve_llm_limits(model_path)
    if ctx_length:
        resolved_ctx = int(ctx_length)
    if max_generation_tokens:
        resolved_max_new = int(max_generation_tokens)
    try:
        from vllm import LLM, SamplingParams
        import chatts.vllm.chatts_vllm
        sampling_params = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=resolved_max_new, stop_token_ids=[151643, 151645], stop=['<|endoftext|>', '<|im_end|>'], n=sample_n)
        llm = LLM(model=model_path, trust_remote_code=True, max_model_len=resolved_ctx, tensor_parallel_size=len(gpu_id.split(',')), gpu_memory_utilization=GPU_MEMORY_UTILIZATION, limit_mm_per_prompt={"timeseries": 150}, enable_prefix_caching=False)
        print(f"[worker {gpu_id}] Initialization finished.")
        ready_cnt.value = ready_cnt.value + 1
        
        while not finished_flag.get():
            if input_queue.empty():
                time.sleep(1)
                continue

            batch_inputs = []
            batch_args = []
            for _ in range(batch_size):
                if not input_queue.empty():
                    try:
                        cur_items = input_queue.get_nowait()
                    except Exception as err:
                        break
                    batch_inputs.append(cur_items[0])
                    batch_args.append(cur_items[1:])
                else:
                    break
            
            if batch_inputs:
                answers = llm.generate(batch_inputs, sampling_params, use_tqdm=False)
                if sample_n > 1:
                    answers = [i.outputs for i in answers]
                    answers = [[j.text for j in i] for i in answers]
                else:
                    answers = [i.outputs[0].text for i in answers]
                # print('=================================')
                # print(answers[0])
                for answer, args in zip(answers, batch_args):
                    output_queue.put((answer, *args))
    except Exception as err:
        logger.error(f"[worker {gpu_id}] {err}")
        traceback.print_exc()
        time.sleep(5)

def worker_dryrun(input_queue: multiprocessing.Queue, output_queue, gpu_id, batch_size, sample_n, finished_flag, ready_cnt, model_path=MODEL_PATH):
    ready_cnt.value = ready_cnt.value + 1
    try:
        while not finished_flag.get():
            if input_queue.empty():
                time.sleep(1)
                continue

            batch_inputs = []
            batch_outputs = []
            batch_args = []
            for _ in range(batch_size):
                if not input_queue.empty():
                    try:
                        cur_items = input_queue.get_nowait()
                    except Exception as err:
                        break
                    batch_inputs.append(cur_items[0])
                    batch_args.append(cur_items[1:-1])
                    batch_outputs.append(cur_items[-1])
                else:
                    break
            
            if batch_inputs:
                # Sleep for 0.1 second
                time.sleep(0.1)

                for output, args in zip(batch_outputs, batch_args):
                    output_queue.put((output, *args))
    except Exception as err:
        logger.error(f"[worker {gpu_id}] {err}")
        traceback.print_exc()
        time.sleep(5)



class LLMClient:
    def __init__(self, model_path=MODEL_PATH, engine=ENGINE, num_gpus=NUM_GPUS, gpu_range: Optional[List[int]]=None, gpus_per_model=GPUS_PER_MODEL, batch_size=BATCH_SIZE, sample_n: int=1, chat_template: Optional[str]=None, system_prompt: str="You are a helpful assistant.", max_model_len: Optional[int]=None, max_generation_tokens: Optional[int]=None, gpu_memory_utilization: Optional[float]=None):
        # Must run before Manager()/Process(): forking after CUDA init breaks the
        # TP workers with "Cannot re-initialize CUDA in forked subprocess".
        ensure_spawn_start_method()

        # Create clients
        manager = multiprocessing.Manager()
        self.input_queue = manager.Queue()
        self.output_queue = manager.Queue()
        self.finished_flag = manager.Value('b', False)
        self.ready_cnt = manager.Value('i', 0)
        self.engine = engine
        self.sample_n = sample_n
        self.model_path = model_path
        self.gpu_memory_utilization = gpu_memory_utilization

        # Per-model context budget (see resolve_llm_limits).
        resolved_ctx, resolved_max_new = resolve_llm_limits(model_path)
        self.ctx_length = int(max_model_len) if max_model_len else resolved_ctx
        self.max_generation_tokens = (
            int(max_generation_tokens) if max_generation_tokens else resolved_max_new
        )

        # Apply chat template   
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=False)
        self.system_prompt = system_prompt
        self.max_input_tokens = max(1, self.ctx_length - INPUT_TOKEN_MARGIN)

        if chat_template:
            self.tokenizer.chat_template = chat_template

        if gpu_range is not None:
            gpu_range = [str(gpu_id).strip() for gpu_id in gpu_range]
            print(f"[LLMClient] Using explicit GPU range: {gpu_range}")
        else:
            visible_gpus = [
                gpu_id.strip()
                for gpu_id in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
                if gpu_id.strip()
            ]
            if visible_gpus:
                gpu_range = visible_gpus
                print(f"[LLMClient] Using CUDA_VISIBLE_DEVICES: {gpu_range}")
            elif CONFIG_GPU_IDS is not None:
                gpu_range = [str(gpu_id).strip() for gpu_id in CONFIG_GPU_IDS]
                print(f"[LLMClient] Using GPU ids from config: {gpu_range}")
            else:
                gpu_range = [str(gpu_id) for gpu_id in range(num_gpus)]

        if not gpu_range:
            raise ValueError("GPU selection is empty. Please set `gpu_ids` or `num_gpus` in config/datagen_config.yaml.")

        self.processes = []
        for idx in range(0, len(gpu_range), gpus_per_model):
            gpu_id_str = ",".join(gpu_range[idx:idx+gpus_per_model])
            print(f"[LLMClient] Starting worker {idx} on GPU {gpu_id_str}")
            if engine == 'llama':
                p = multiprocessing.Process(target=worker_llama_cpp, args=(self.input_queue, self.output_queue, gpu_id_str, batch_size, sample_n, self.finished_flag, self.ready_cnt, model_path))
            elif engine == 'vllm':
                p = multiprocessing.Process(target=worker_vllm, args=(self.input_queue, self.output_queue, gpu_id_str, batch_size, sample_n, self.finished_flag, self.ready_cnt, model_path, self.ctx_length, self.max_generation_tokens, self.gpu_memory_utilization))
            elif engine == 'vllm-ts':
                p = multiprocessing.Process(target=worker_vllm_ts, args=(self.input_queue, self.output_queue, gpu_id_str, batch_size, sample_n, self.finished_flag, self.ready_cnt, model_path, self.ctx_length, self.max_generation_tokens))
            elif engine == 'dryrun':
                p = multiprocessing.Process(target=worker_dryrun, args=(self.input_queue, self.output_queue, gpu_id_str, batch_size, sample_n, self.finished_flag, self.ready_cnt, model_path))
            else:
                raise NotImplementedError(f"Unrecognized inference engine: {engine}")
            self.processes.append(p)
            p.start()
        
        print(f"[LLMClient] {len(self.processes)} workers started.")

    def _raise_if_worker_died(self, stage: str) -> None:
        """Fail fast instead of blocking forever on a queue nobody feeds."""
        dead = [p.pid for p in self.processes if not p.is_alive()]
        if dead:
            raise RuntimeError(
                f"[LLMClient] worker process(es) {dead} died during {stage} "
                f"(model={self.model_path}). Scroll up for the worker traceback: "
                "the usual causes are KV-cache OOM (max_model_len too large), "
                "an unsupported attention backend, or a flash-attn/CUDA mismatch."
            )

    def wait_for_ready(self, timeout: Optional[float] = None):
        deadline = None if not timeout else time.time() + float(timeout)
        while self.ready_cnt.value < len(self.processes):
            self._raise_if_worker_died("startup")
            if deadline is not None and time.time() > deadline:
                raise TimeoutError(
                    f"[LLMClient] only {self.ready_cnt.value}/{len(self.processes)} "
                    f"workers became ready within {timeout}s (model={self.model_path})"
                )
            time.sleep(1)
        print(f"[LLMClient] All workers are ready!")

    def _apply_chat_template(self, prompt: str) -> str:
        conversation = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt}
        ]
        token_ids = self.tokenizer.apply_chat_template(
            conversation,
            tokenize=True,
            add_generation_prompt=True,
        )
        token_ids = self._normalize_token_ids(token_ids)
        # debug
        full_prompt = self.tokenizer.decode(
            token_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        return full_prompt

    def _normalize_token_ids(self, token_ids: Any) -> List[int]:
        """Return a plain list[int] from tokenizer outputs accepted by different model tokenizers."""
        if hasattr(token_ids, "get"):
            input_ids = token_ids.get("input_ids")
            if input_ids is not None:
                token_ids = input_ids

        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()

        if isinstance(token_ids, tuple):
            token_ids = list(token_ids)

        if token_ids and isinstance(token_ids[0], (list, tuple)):
            token_ids = token_ids[0]

        return [int(token_id) for token_id in token_ids]

    def _prepare_input_text(self, prompt: str, *, use_chat_template: bool = True, prompt_token_ids: Optional[List[int]] = None) -> Union[str, Dict[str, List[int]]]:
        prompt = str(prompt)
        if prompt_token_ids is not None:
            token_ids = prompt_token_ids
        elif use_chat_template:
            token_ids = self.tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt},
                ],
                tokenize=True,
                add_generation_prompt=True,
            )
        else:
            token_ids = self.tokenizer.encode(prompt, add_special_tokens=False)

        token_ids = self._normalize_token_ids(token_ids)
        logger.info("[LLMClient] input tokens: {}", len(token_ids))

        if len(token_ids) > self.max_input_tokens:
            logger.warning(
                "[LLMClient] Truncating input from {} to {} tokens.",
                len(token_ids),
                self.max_input_tokens,
            )
            token_ids = token_ids[: self.max_input_tokens]

        if self.engine == 'vllm':
            return {"prompt_token_ids": token_ids}

        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

    def llm_batch_generate(self, batch_prompts: List[str], batch_timeseries: Optional[List[List[np.ndarray]]] = None, dryrun_outputs: Optional[Union[List[str], List[List[str]]]] = None, use_chat_template=True, sampling_params=None, show_progress: bool = True, prompt_token_ids: Optional[List[List[int]]] = None):
        if prompt_token_ids is not None:
            if self.engine != 'vllm':
                raise ValueError("Pre-tokenized prompts require the vllm engine")
            if len(prompt_token_ids) != len(batch_prompts):
                raise ValueError("Tokenized prompts must align with batch_prompts")
        if batch_timeseries is not None:
            assert len(batch_prompts) == len(batch_timeseries), f"len(batch_prompts) != len(batch_timeseries): {len(batch_prompts)} != {len(batch_timeseries)}"
            assert self.engine in ['vllm-ts', 'dryrun'], f"Only vllm-ts or dryrun engine supports timeseries data."

        while not self.output_queue.empty():
            self.output_queue.get()
        self.finished_flag.set(False)

        total_cnt = 0

        if dryrun_outputs is not None:
            logger.warning(f"[llm_batch_generate] Dryrun mode. {len(batch_prompts)=}, {len(dryrun_outputs)=}")

        for i, item in enumerate(batch_prompts):
            inputs = self._prepare_input_text(
                item,
                use_chat_template=use_chat_template,
                prompt_token_ids=None if prompt_token_ids is None else prompt_token_ids[i],
            )
            if batch_timeseries is not None:
                inputs = {
                    "prompt": inputs,
                    "multi_modal_data": {
                        "timeseries": batch_timeseries[i]
                    }
                }
            if dryrun_outputs is not None:
                self.input_queue.put((inputs, i, item, dryrun_outputs[i]))
            elif sampling_params is not None:
                self.input_queue.put((inputs, i, item, sampling_params))
            else:
                self.input_queue.put((inputs, i, item))
            total_cnt += 1

        answer_dict = {}

        last_progress = time.time()
        with tqdm(
            total=total_cnt,
            desc="Generating",
            disable=not show_progress,
        ) as pbar:
            while len(answer_dict) < total_cnt:
                try:
                    line = self.output_queue.get(timeout=30)
                except Empty:
                    self._raise_if_worker_died("generation")
                    if (
                        WORKER_STALL_TIMEOUT > 0
                        and time.time() - last_progress > WORKER_STALL_TIMEOUT
                    ):
                        raise TimeoutError(
                            f"[LLMClient] no generation output for "
                            f"{WORKER_STALL_TIMEOUT}s with "
                            f"{total_cnt - len(answer_dict)}/{total_cnt} "
                            f"prompt(s) outstanding (model={self.model_path}). "
                            "Lower max_model_len / llm_batch_size, or raise "
                            "worker_stall_timeout_seconds in config/datagen_config.yaml."
                        )
                    continue
                last_progress = time.time()
                pbar.update()

                # Append to answer
                answer_dict[line[1]] = line[0]
        
        answer_list = []
        for i in range(len(batch_prompts)):
            if i not in answer_dict:
                answer_list.append(None)
            else:
                answer_list.append(answer_dict[i])

        return answer_list

    def kill(self, join_timeout: float = 30.0):
        """Shut the workers down without hanging forever on a stuck vLLM loop."""
        self.finished_flag.set(True)
        print(f"[LLMClient] Killing workers...")
        deadline = time.time() + max(1.0, join_timeout)
        for p in self.processes:
            p.join(timeout=max(1.0, deadline - time.time()))
        for p in self.processes:
            if p.is_alive():
                print(f"[LLMClient] worker pid={p.pid} did not exit; terminating.")
                p.terminate()
        for p in self.processes:
            p.join(timeout=10.0)
            if p.is_alive():
                p.kill()
        print(f"[LLMClient] All workers have been killed!")


def parse_llm_json(json_string, special_words=None):
    json_string = json_string.replace('```json', '').replace('```', '')
    json_string = repair_json(json_string)
    
    return json.loads(json_string)

def match_metric_name(metric: str, sentence: str) -> bool:
    pattern = r'[^\u4e00-\u9fa5a-zA-Z]'
    sentence = re.sub(pattern, '', sentence).lower()
    metric = re.sub(pattern, '', metric).lower()

    return metric in sentence
