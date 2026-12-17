#!/bin/bash
cd "${KSPACE_ROOT:-${SLURM_SUBMIT_DIR:-.}}"
${KPY:-./kpy} code/scripts/sim_us_rf.py --out results/xmod/us_rf_size.csv --tasks size --snrs 30,10,0 --seeds 0,1,2 --steps 3000
for rho in 0.5 0.7 0.85; do
  ${KPY:-./kpy} code/scripts/sim_us_rf.py --out results/xmod/us_rf_density_rho$rho.csv --tasks density --snrs 30,10,0 --seeds 0,1,2 --steps 3000 --rho $rho
done
