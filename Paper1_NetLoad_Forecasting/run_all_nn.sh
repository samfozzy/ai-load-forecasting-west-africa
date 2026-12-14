#!/bin/bash
cd /home/claude/pipeline
for s in 42 7 123 2024 31415 1 99 777 1234 8888; do
  for m in tft tft_novsn tft_noattn lstm; do
    [ -f out/preds/${m}_s${s}.npz ] || python3 train_nn.py $m $s
  done
  [ -f out/preds/tft_nwp_s${s}.npz ] || python3 train_nn.py tft $s nwp
done
echo ALL_NN_DONE
