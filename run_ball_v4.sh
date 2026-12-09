#!/bin/bash
# ball_v4: same recipe as ball_v3_a2 (init from the PRODUCTION JOINT weights rtdetr_1920_v11 with a reset 1-class head, imgsz 1920
# rect batch 1, AdamW lr0 1e-4, --warmup-bias-lr 0.0, 25 epochs, patience 10) on ball_v4 = ball_v3 + Ball Check ball/corrected frames
# recovered by footy-track PR #157 (311 train + 23 val), train capped at 150 frames/clip: 1499 train / 363 val (see manifest.yaml).
# Only val gain: 23 in-match-eval frames, all arsenal_mancity (2025): ball_v4 val still has NO 2026-27 frames.
# ~1499 imgs x ~0.36 s + val => ~10 min/epoch, <= ~4.2 GPU-h.
# Stage (on merlin):  bash sync_ball_v4_to_desktop.sh
# Launch on the desktop:  tmux new -d -s ball_v4 'bash ~/footy-track-jobs/ball-train-prep/run_ball_v4.sh'
# Then, on merlin:        TAG=ball_v4 bash post_ball_eval.sh     (DATASET defaults to training_datasets/ball_v4)
# Preconditions (checked below): GPU idle; also confirm the Prefect gpu pool is empty (pf.sh status / flow-run ls).
trap '' INT HUP   # an ssh hiccup once delivered KeyboardInterrupt into augmentation and killed a run
cd ~/footy-track-jobs/ball-train-prep
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
[ "${used:-9999}" -lt 500 ] || { echo "GPU busy (${used} MiB used); refusing to start"; exit 1; }
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 30 > ~/footy-track-jobs/ball-train-prep/vram_ball_v4.csv &
VP=$!
PYTHONPATH=$PWD/src ~/code/jobs-cache/footy-venv/bin/python -m footy_track.scripts.train_object_detector \
  --model ~/footy-track-web/repo/model_saves/detector/rtdetr_1920_v11/best.pt \
  --local-dataset ~/footy/staging/ball_v4 --imgsz 1920 --rect --batch 1 --epochs 25 --patience 10 --freeze 0 \
  --optimizer AdamW --lr0 1e-4 --warmup-bias-lr 0.0 --workers 4 --cache none --device 0 \
  --project ~/footy/runs/ball_train --name-prepend ball_v4 "$@" 2>&1 | tee ball_v4.log
kill $VP 2>/dev/null
