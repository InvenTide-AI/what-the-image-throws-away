#!/bin/bash
#SBATCH --job-name=kspb
#SBATCH --partition=short-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/%x_%j.out
# Usage: sbatch run_cell.sbatch <args for kspacebench.train ...>
# One cell = (store, task, scenario, arm, seed). Idempotent: skips if metrics.json exists.
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "${KSPACE_ROOT:-${SLURM_SUBMIT_DIR:-.}}"
${KPY:-./kpy} -m kspacebench.train --workers 14 "$@"
