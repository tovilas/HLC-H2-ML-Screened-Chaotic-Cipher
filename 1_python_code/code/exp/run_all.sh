#!/bin/sh
# Runs every experiment of the HLC-H2 paper in order (about 2 hours on 4 CPU cores).
set -e
cd "$(dirname "$0")"
python3 train_screen.py          # writes ../src/hlc_h2_screen.json (already included; rerun only to retrain)
python3 exp_main.py
python3 exp_ablation.py
python3 exp_screen.py
python3 exp_nist.py
python3 exp_nd_data.py
for part in 0 1 2 3; do
  ND_THREADS=1 ND_TRAIN=20000 ND_EPOCHS=5 python3 -c "
import exp_nd_train as T
jobs = T.ALL_JOBS[$part::4]
for j in jobs: T.run_job(j)" > ../results/log_nd_$part.txt 2>&1 &
done
wait
python3 build_values.py
python3 make_figures.py
