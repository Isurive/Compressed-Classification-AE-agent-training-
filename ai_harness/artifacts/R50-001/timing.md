# R50-001 S5 timing (phase 0)

- Timing run: phase-A run dense M8192 lr1e-4_w10, source, seed 42 (counts as one of the 54 dense phase-A runs).
- Measured: 128.0 s for the 20-epoch run (train_seconds in its done.json; includes building the ResNet-50 and loading the cached features). GPU memory in use after the run: about 1.2 GB of 16 GB. best.pt (head only, backbone stripped) 99.9 MB; no last.pt written.
- Revised total: phase A about 53 x 128 s (dense) + 54 x ~30 s (linear) = about 2.3 h; phase B 21 x 128 s + 21 x ~30 s = about 55 min; total about 3.3 h of GPU (plan estimate 3-3.5 h).
