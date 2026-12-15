# LDCT Full Dataset V1 tuning

The prepared cohort lives on DGX at
`~/raid/Clara/ldct_full_dataset_v1`. It contains 50 low/full-dose pairs and
the draft split places 35 patients in training, 8 in validation, and 7 in test.
Use only `04_MANIFESTS/draft_split_v2/trainval_manifest.csv` for model tuning.
Do not put the test manifest or test patients into training, checkpoint
selection, or hyperparameter decisions.

The new DGX launcher reads the existing NIfTI volumes directly. It does not
run rclone, copy DICOM, regenerate the split, or resume a checkpoint from the
five-patient pilot. Before starting, it checks the train/validation patient
counts, verifies that no patient crosses those splits, confirms all NIfTI
paths resolve, and compares low/full volume geometry.

From `~/raid/Clara/ldct-luna` on DGX:

```bash
git pull origin main
bash scripts/start_ldct_full_v1_tuning.sh
```

The first run establishes a baseline with the existing model and loss:

- Small residual 3D U-Net
- AdamW, learning rate `1e-4`
- L1 loss on HU values clipped to `[-1000, 1000]`
- Patches `64 × 128 × 128`
- 100 epochs, 200 steps per epoch, eight patches per loaded patient pair
- Best checkpoint selected on the 8 validation patients by patch PSNR

The runner writes a new run directory under
`~/raid/Clara/ldct_work/overnight_runs/` and keeps the model, config, manifest,
metrics and inference comparison together. Monitor it with:

```bash
cat ~/raid/Clara/ldct_work/overnight_latest/status.json
tail -F ~/raid/Clara/ldct_work/overnight_latest/training.log
cat ~/raid/Clara/ldct_work/overnight_latest/morning_report.json
```

Keep the seven-patient test cohort locked until the tuning choices and final
checkpoint are frozen. Review the claimed overlap audit against the prior
experiment manifests before describing those seven patients as an independent
external evaluation. If the data team changes patient membership, pairings,
normalization, or geometry, rerun the split and manifest preflight and train
fresh weights.

Later tuning runs can change one setting at a time while reusing the same
train/validation manifest. For example, set `LDCT_LR=3e-4` for a learning-rate
candidate. Every run gets a new checkpoint directory. Do not use test metrics
to select among these candidates.

## Resume an interrupted run

The resume launcher continues from an existing run's `model/latest.pth` and
the exact `training_manifest.csv` saved with it. It checks the checkpoint's
manifest fingerprint, defaults to GPU 1, refuses to start if that GPU is busy,
and prevents duplicate workers for the same run. It runs detached with `nohup`
and `setsid`, and records a PID, a separate resume status file, and an append-only
training log. If interrupted again, invoke the same command to resume from the
latest checkpoint.

For the interrupted run `20261215_141944_1188039`:

```bash
cd ~/raid/Clara/ldct-luna
git pull origin main
bash scripts/resume_ldct_full_v1_tuning.sh \
  ~/raid/Clara/ldct_work/overnight_runs/20261215_141944_1188039
```

Monitor it with:

```bash
tail -F ~/raid/Clara/ldct_work/overnight_runs/20261215_141944_1188039/training_resume.log
cat ~/raid/Clara/ldct_work/overnight_runs/20261215_141944_1188039/resume_status.json
```

The resume command defaults to a six-hour window and GPU 1. Set
`LDCT_TUNING_HOURS` to change the window or `LDCT_GPU` to explicitly select a
different device. It will not silently switch away from a busy GPU 1.
