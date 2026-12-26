"""Run the nezha sampled stage with one validator per GPU.

Same prompts, model and selection rules as the plain module; only the parallel
layout differs: gpu_per_model=1 and one 96-prompt queue batch per worker.
"""
import functools
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())


def main():
    import utils.llm_utils as llm

    workers = len([g for g in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if g.strip()])
    llm.BATCH_SIZE = llm.BATCH_SIZE * workers
    llm.LLMClient = functools.partial(llm.LLMClient, gpus_per_model=1)
    sys.argv = ["nezha_extract_context_evidence", "--mode", "sampled",
                "--test-positive", "1", "--test-negative", "6"]
    runpy.run_module("preprocessing.nezha_extract_context_evidence", run_name="__main__")


if __name__ == "__main__":
    main()
