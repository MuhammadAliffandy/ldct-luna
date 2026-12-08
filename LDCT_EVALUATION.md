# Evaluate the saved LDCT implementation

Run from the DGX repository after pulling the changes:

```bash
cd ~/raid/Clara/ldct-luna
git pull origin main
~/raid/Clara/envs/ldct-cpython/bin/python -I -u scripts/evaluate_ldct_run.py \
  --run-dir "$HOME/raid/Clara/ldct_work/overnight_runs/20261208_100217_2849939" \
  --infer-missing
```

This evaluates the known 100-epoch residual 3D U-Net run. It does not train
another model or acquire more images. A different completed run can be passed
with `--run-dir`. The actual patient count comes from that run's frozen
`training_manifest.csv`; a discovery plan for 20 candidates does not change it.

## Protocol

- Evaluate every `val` case in the frozen manifest. Training patients are not
  used as validation. These patients were used for checkpoint selection, so
  this is not an independent final test.
- Require the checkpoint's manifest fingerprint, architecture, normalization,
  completed epoch and completed validation to agree with the saved run.
- Reuse `predictions/denoised.nii.gz` only when the accompanying report's case,
  manifest, checkpoint and epoch match, and the relevant files do not have
  newer modification times. The original inference report was not content-hash
  bound when created; this reuse check cannot retrospectively prove provenance.
- With `--infer-missing`, generate missing predictions from the saved checkpoint
  using the existing inference script and an idle permitted GPU. Existing GPU
  jobs are left running; if none is idle, that case is reported as failed.
  Inference logs are saved per case. Without this flag, missing predictions are
  reported rather than generated. Existing predictions can be evaluated on CPU.
- Require equal size, spacing, origin and direction for all three scalar 3D
  volumes. No registration or resampling is performed.
- Clip each array to HU `[-1000,1000]` for metrics, using a fixed PSNR range of
  2000 HU. Report MAE, RMSE, signed HU bias and PSNR for all voxels and a second
  region defined once from reference HU > -950. This intensity region is not
  lung/body segmentation and may include noise or non-anatomical objects.
- Record output change relative to input, including a numerical identity check
  with 0.001 HU tolerance. This tolerance is not a clinical quality criterion.
- Accumulate metrics in small slice blocks. Average cases within each patient,
  then average patient values with equal weight. PSNR is not summed. Exact
  matches have null PSNR with an explicit flag, avoiding JSON infinities; an
  empty region also has null metrics with zero voxels.

## Outputs

Each invocation writes a new `RUN/evaluations/YYYYMMDD_HHMMSS_PID/` directory,
or the new, nonexisting directory specified with `--output`.

- `evaluation_report.json`: protocol, patient IDs, checkpoint-selection check,
  per-case metrics, patient means, failures and SHA256 hashes of files at
  evaluation time. A changing source/prediction/checkpoint excludes that case.
- `training_manifest.csv`: the frozen manifest copied for this evaluation.
- `case_001/comparison_lung.png` and `comparison_soft_tissue.png`: matching
  axial, coronal and sagittal planes with physical aspect ratio and the same
  window for input, output and reference, plus absolute error. These are native
  array views without radiological reorientation.
- `case_001/inference/`: a newly generated prediction and its original inference
  report when no reusable prediction was available.

If the best validation PSNR recorded in `metrics.jsonl` disagrees with
`best.pth`, the evaluator preserves both, records a warning and evaluates the
actual saved checkpoint. It does not invent or restore lost weights. Failed
cases are listed and excluded from the means; the command exits nonzero if any
case failed. Check expected/completed counts before interpreting an aggregate.

Inspect previews for smoothing and structure changes. Numerical improvement
alone does not demonstrate preservation of nodules or clinical performance.
