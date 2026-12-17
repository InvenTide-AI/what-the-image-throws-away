#!/bin/bash
#SBATCH --job-name=kspb-arr
#SBATCH --partition=short-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/%x_%A_%a.out
# Usage: sbatch --array=0-N%K run_cells_array.sbatch CELLS_FILE   (one line of train args per cell)
set -euo pipefail
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$1")
echo "cell $SLURM_ARRAY_TASK_ID: $LINE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "${KSPACE_ROOT:-${SLURM_SUBMIT_DIR:-.}}"
eval ${KPY:-./kpy} -m kspacebench.train --workers 14 $LINE
