# DGX overnight LDCT pilot

From the DGX repository terminal, start the runner with:

```bash
git pull origin main
bash scripts/start_ldct_overnight.sh
```

Wait for `Runner launched, PID=...`. The process runs with nohup and redirected
input/output, so normal SSH disconnection does not end it. The setup uses the
verified CPython interpreter and the existing rclone configuration; no login
or new approval prompt is expected during the run. The script checks required
tools before launching. It can find rclone in the previous Conda environment
if needed. That executable's environment is not used as the Python interpreter.

## Planned work

- Target: 20 distinct `C###` patient folders, one nonempty low-dose image
  series per folder, plus candidate full-dose sibling reconstructions.
- This is an exploratory pilot size, not a sample-size justification or the
  entire TCIA collection. Actual patient IDs come from DICOM metadata.
- Up to two hours are reserved for acquisition. Existing identical files are
  skipped by rclone. Network/listing calls have finite retries/timeouts.
- Only locally staged reconstructed images are used. Source projections and
  the mounted Drive filesystem are excluded from training.
- Copy counts/bytes are compared with remote folder listings; partial or
  unaccounted-for copies are excluded. This cannot prove the remote source
  itself is a complete TCIA series. Usual DICOM geometry checks still apply.
- Previous pair-specific reviews remain bound to file hashes and metadata.
  C002's original limited review note is retained, without upgrading its scope.

## Use the existing Drive mount

An absolute `--source` reads the mounted directory without starting rclone CLI
commands or asking for credentials. Only reconstructed low-dose images and
full-dose image siblings are copied; projection folders are skipped. The mount
itself still needs its existing Google Drive connection and may encounter the
same API quota. Copy progress reports bytes and percent for each selected folder.
Unchanged files are reused by size and timestamp; interrupted files have a
`.ldct-partial` suffix and are replaced on rerun. Source counts and bytes must
match the completed local series before conversion and pairing. This is not a
checksum or proof that the Drive source contains every original TCIA instance.
The runner first lists candidates, then copies low/full sibling groups together
so that acquisition can retain usable candidate pairs when its budget expires.

Mounted IDC layouts such as `DICOM_IDC_GCS/.../C074/<StudyUID>/CT_<SeriesUID>`
are classified from sampled DICOM headers, using `stop_before_pixels=True`.
The sample must identify reconstructed CT, a known low/full-dose image
description, and patient/study/series identifiers consistent with the folder.
Projections and scouts remain excluded. This identifies staging candidates;
inventory, complete-copy checks, geometry and alignment screening still apply
to the copied data before paired training.

Directory/header/size reads that raise an OS error get one retry, then the
unreadable candidate is skipped and recorded. `discovery_status.json` is updated
during scanning with candidates, errors and whether the target/directory limit
was reached. A scan with read errors is explicitly incomplete. No successful
previous staging plan is replaced when the new scan finds no candidates.
Full-dose discovery records errors and unmatched low-dose candidates in
`counterpart_status.json`. Failed copy attempts retain partial files, return a
failure status, and do not qualify as complete local series. These safeguards
do not repair the underlying Drive mount or establish why it returned EIO.

To inspect only the newly found IDC branch without copying image series:

```bash
~/raid/Clara/envs/ldct-cpython/bin/python -I -u scripts/stage_ldct_rclone.py \
  --source "$HOME/raid/Clara/new_drive/LDCT_and_Projection_Data_Chest/DICOM_IDC_GCS" \
  --destination "$HOME/raid/Clara/ldct_discovery_idc" --patient-limit 20
```

For a bounded acquisition attempt followed by training on the usable local data:

```bash
cd ~/raid/Clara/ldct-luna
git pull origin main
bash scripts/start_ldct_overnight.sh \
  --source "$HOME/raid/Clara/new_drive/LDCT_and_Projection_Data_Chest/DICOM_NBIA" \
  --patients 20 --acquisition-hours 0.25 --hours 4 --epochs 100 --steps 200
```

Acquisition has a 15-minute budget, then the runner prepares local copies and
trains automatically. Twenty is a target, not a guaranteed accepted count.
Inspect `matched_patient_ids` and `validation_patients` in status.json. Existing
run directories and checkpoints are retained; a changed cohort starts fresh
weights. The new run can contain fewer patients if transfers or pairing fail.
Use `tail -F ~/raid/Clara/ldct_work/overnight_latest/runner.log` for the overall
phase, `stage_low.log` / `stage_full.log` for transfer progress, and `training.log`
once training starts. The four-hour budget is a ceiling, not a requested minimum.

## Unattended treatment of different Frame of Reference UIDs

Human review is not fabricated. The runner explicitly enables a separate
automated exploratory screen only when patient, study, kernel, slice metadata
and native voxel grid agree and the only block is different frame UIDs.
It uses clipped/smoothed 3 mm images, global and regional intensity correlation,
and a coarse phase-correlation shift estimate. Passing requires global NCC
>=0.97, zero estimated coarse shift, at least eight informative regions, and
>=90% of those regions with NCC >=0.90. Missing metadata, differing geometry,
ambiguous target series or a failed screen remain excluded.

Passing pairs are recorded as `frame_uid_exception_auto_screened`, with the
screen measurements in `pairing_assessment.json`. They are not stored as human
review decisions. This coarse screen cannot prove subvoxel/local alignment
or replace full-volume research review. The run and its validation results
remain exploratory. The synthetic tests check same/noisy versus translated
volumes and insufficient contrast; the thresholds have not been clinically
validated on the actual DGX cohort.

## Training, fallback and stopping

With >=3 accepted patients, start a fresh small residual 3D U-Net. Keep C002
in training. Allocate 20% of the accepted patients to validation, at least one
and at most four (16 train / 4 val if 20 pass). The manifest and patient IDs
are frozen in the run directory. No smoke checkpoint is reused for this split.
One idle permitted GPU is chosen; the runner respects CUDA_VISIBLE_DEVICES and
does not terminate another GPU process. If GPUs remain busy, status records
the wait and stops at the training deadline.

Training uses 200 steps per epoch, eight random patches from a loaded pair
before selecting another, BF16, gradient clipping, and checkpoints after each
epoch, as well as after the first update, every 25 steps and before validation.
Raw image caches are memory-mapped from disk and patches are normalized on
demand, reducing anonymous RAM allocation when switching patients.
`best.pth` is selected by deterministic validation patch PSNR;
`latest.pth` also saves interrupted-epoch progress. Resume requires an identical
manifest fingerprint. If training fails, one smaller-patch retry uses the last
checkpoint when available. Changing patch shape can change model behavior;
the retry configuration is logged.

If fewer than three patients pass, the runner uses only the existing reviewed
C002 pilot manifest. This fallback is explicitly `fallback_smoke_no_validation`
and capped at 30 total epochs. Compatible old smoke weights can be copied into
the new run before continuation; the original files are preserved. It is not
reported as independent validation or as a completed 20-patient experiment.
If even the reviewed fallback is unavailable, status reports `blocked` and
the actual reason rather than waiting for interaction.

The default end is the next 08:00 Asia/Jakarta. Training stops around 07:50,
saving the current weights, to reserve time for an inference comparison.
Commands still running at the overall deadline receive SIGTERM, with up to
90 seconds for cleanup before termination. Model training handles SIGTERM
at a batch boundary and saves a partial epoch. Final inference uses a validation
case if available, otherwise the C002 fallback. A final JSON report records
the mode, actual split, errors and checkpoints even if a later stage fails.
The script has local CPU/mock orchestration tests; this overnight job has not
been launched on DGX by the coding workspace.

## Monitoring and morning files

```bash
cat ~/raid/Clara/ldct_work/overnight_latest/status.json
tail -F ~/raid/Clara/ldct_work/overnight_latest/training.log
cat ~/raid/Clara/ldct_work/overnight_latest/morning_report.json
```

Each start gets a new `overnight_runs/YYYYMMDD_HHMMSS_PID/` directory.
`overnight_latest` points to the newest successfully launched runner. A lock
prevents overlapping overnight runners for the same work directory.

- `runner.log` and phase-specific logs: progress and errors.
- `status.json`: current phase and actual outcomes.
- `training_manifest.csv` and `.split.json`: frozen experiment split.
- `model/best.pth`, `model/latest.pth`, `model/metrics.jsonl`: trained outputs.
- `predictions/comparison.png`, `predictions/metrics.json`: final case comparison,
  if inference completed before the deadline.
- `morning_report.json`: final report. Check its mode and error/status fields;
  a launch message alone does not prove acquisition or training succeeded.

To request a graceful stop:

```bash
kill -TERM "$(cat ~/raid/Clara/ldct_work/overnight_latest/runner.pid)"
```

Optional settings are passed through the launcher:

```bash
bash scripts/start_ldct_overnight.sh --patients 20 --until '2026-12-08T08:00:00+07:00'
```

Choose a future timestamp at least 30 minutes away. The simple default command
calculates the next morning automatically.

## Recover training from the already prepared five-patient split

The reported first overnight run retained C002, C004, C012, C016 and C021, with
one validation patient. Acquisition exited with code 1; both training attempts
were killed by SIGKILL (-9) after roughly 13–15 seconds without a runner timeout.
Those return codes alone do not establish an OOM cause. A later manual GPU-1
run completed two training steps and validation. The source acquisition errors
remain a separate issue in `stage_low.log` and `stage_full.log`.

For recovery, train directly from that frozen split. This bypasses rclone,
staging, pairing and split reassignment. The launcher resolves the old manifest
path before moving `overnight_latest` to the new run, so the old manifest and
reports remain intact. GPU 1 is used only if idle and permitted; otherwise the
runner waits within its time budget:

```bash
git pull origin main
bash scripts/start_ldct_overnight.sh \
  --existing-manifest ~/raid/Clara/ldct_work/overnight_latest/training_manifest.csv \
  --gpu 1 --hours 2 --epochs 50 --steps 100
```

This starts fresh weights for the preserved 4/1 split, stops after at most 50
epochs or its two-hour budget (with inference time reserved), and retains the
smoke checkpoint separately. Read the new `status.json` and `training.log`.
Logs now start before heavy Python imports, include process limits, and record
signal/exit information in the morning report. CPU diagnostics and tests verify
train/validation/resume and preserving weights before a simulated validation
failure; the actual DGX SIGKILL source has not been established or reproduced
by this workspace. If the OS/admin/scheduler sends SIGKILL again, a Python
handler cannot prevent it; use process/cgroup/kernel evidence to identify it.
