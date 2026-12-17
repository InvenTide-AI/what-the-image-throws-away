#!/bin/bash
cd "${KSPACE_ROOT:-${SLURM_SUBMIT_DIR:-.}}"
for rho in 0.05 0.15 0.3; do ${KPY:-./kpy} code/scripts/sim_us_rf.py --out results/xmod/us_cal_rho$rho.csv --tasks density --snrs 30 --reps RF,ENV,BMODE --seeds 0 --steps 1500 --rho $rho; done
${KPY:-./kpy} code/scripts/sim_us_rf.py --out results/xmod/us_cal_size.csv --tasks size --snrs 30 --reps RF,ENV --seeds 0 --steps 1500
