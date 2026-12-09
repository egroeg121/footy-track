#!/bin/bash
# Run ON MERLIN: copy ball_v4 (hard links are dereferenced) and the training scripts to the desktop. No training is started.
set -euo pipefail
D=george@100.74.96.107
ssh -o ConnectTimeout=10 $D true
rsync -a --info=stats1 /mnt/storage/footy_data/training_datasets/ball_v4/ $D:~/footy/staging/ball_v4/
# rewrite data.yaml's path for the desktop
ssh $D "sed -i 's|^path:.*|path: /home/george/footy/staging/ball_v4|' ~/footy/staging/ball_v4/data.yaml"
rsync -a --exclude __pycache__ /home/george/footy-track-wt/ball-train-prep/{run_ball_v4.sh,run_ball_v3.sh,post_ball_eval.sh,src,scripts} $D:~/footy-track-jobs/ball-train-prep/
