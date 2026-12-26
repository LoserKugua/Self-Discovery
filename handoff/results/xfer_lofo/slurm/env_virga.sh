# Shared settings for Virga jobs. Source from a script whose cwd is the repo root.
# Compute nodes mount a different /home than the login node, so jobs run from a
# copy of the repo on /scratch3 (refresh it with bq_workspace/sync_code.sh).
export SD_CODE="/scratch3/$USER/self_discovery/code"
export SD_SIF="${SD_SIF:-/scratch3/$USER/containers/vllm_llamafactory_infer_bq.sif}"
export SD_ENV_ROOT="${SD_ENV_ROOT:-/scratch3/$USER/envs/self_discovery}"
export SD_CACHE="/scratch3/$USER/self_discovery/cache"

# sd_run <mindlog|swift> <command...>: run inside the container with that venv first on PATH.
sd_run() {
  local env="$SD_ENV_ROOT/$1"; shift
  local nv=()
  [[ -n "${SLURM_JOB_GPUS:-}${CUDA_VISIBLE_DEVICES:-}" ]] && nv=(--nv)
  apptainer exec "${nv[@]}" --bind /scratch3 \
    --env PREPEND_PATH="$env/bin" \
    --env VIRTUAL_ENV="$env" \
    --env HF_HOME="/scratch3/$USER/.cache/huggingface" \
    --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 --env HF_DATASETS_OFFLINE=1 \
    --env XDG_CACHE_HOME="$SD_CACHE" --env TRITON_CACHE_DIR="$SD_CACHE/triton" \
    --env TORCH_EXTENSIONS_DIR="$SD_CACHE/torch_ext" --env VLLM_CACHE_ROOT="$SD_CACHE/vllm" \
    --env PYTHONUNBUFFERED=1 --env PYTHONNOUSERSITE=1 --env TMPDIR=/tmp \
    "$SD_SIF" "$@"
}
