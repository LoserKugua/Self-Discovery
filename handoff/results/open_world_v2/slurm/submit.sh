#!/usr/bin/env bash
# Submit the Route 1.1 jobs from the frozen copy code_ow2 (login node).
set -euo pipefail
cd "/scratch3/$USER/self_discovery/code_ow2"
J=bq_workspace/ow2; ids=bq_workspace/logs/ow2_jobs.tsv
[ ! -s "$ids" ] || { echo "already submitted, see $ids" >&2; exit 1; }
sub() { local n=$1; shift; printf '%s\t%s\n' "$(sbatch --parsable --job-name="sd-ow2-$n" "$@")" "$n" | tee -a "$ids"; }
for k in lofoa lofob lofoc; do sub "base-$k" --export=ALL,SRC=$k $J/base_v2.slurm; done
sub noinj-lofob --export=ALL,SRC=lofob,FLAGS=--drop-injection-logs $J/base_v2.slurm
sub olddigest $J/olddigest.slurm
for k in src22 src25; do sub "zfix-$k" --export=ALL,SRC=$k $J/zfix_v2.slurm; done
