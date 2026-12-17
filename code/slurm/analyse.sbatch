#!/bin/bash
#SBATCH --job-name=kanalyse
#SBATCH --partition=medium
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/%x_%j.out
# Usage: sbatch analyse.sbatch <grid_dir> [analyse.py args]
set -euo pipefail
cd "${KSPACE_ROOT:-${SLURM_SUBMIT_DIR:-.}}"
${KPY:-./kpy} code/scripts/analyse.py "$@"
