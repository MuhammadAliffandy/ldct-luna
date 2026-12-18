# LDCT restoration architecture study

## Evidence and scope

The completed local validation experiments cluster around 57–60 HU MAE.
The strongest recorded whole-volume MAE is 57.357 HU with hard patch sampling.
The 80% reduction target is 30.864 HU for the same eight validation patients.
The remaining gap is approximately 26.493 HU. A contribution table shows that
most residual absolute error lies in regions with medium/high reference
gradients. Those regions also contain noise and possible acquisition mismatch.
The contribution table alone cannot establish misregistration or model capacity
as the cause.

| Primary source | Evidence relevant to this project | Limit of transfer |
| --- | --- | --- |
| Eulig et al., Medical Physics 2024, [paper](https://doi.org/10.1002/mp.17379), [authors' benchmark](https://github.com/eeulig/ldct-benchmark) | Compares LDCT denoisers under a common protocol. Chest results include RED-CNN 28.36 dB and ResNet 28.42 dB. Architecture novelty did not consistently improve performance. | Split, intensity normalization, aggregation, and test cases must match before making numerical comparisons. |
| Chen et al., IEEE TMI 2017, [RED-CNN](https://arxiv.org/abs/1702.00288) | Establishes residual encoder-decoder learning with shortcut connections for paired LDCT denoising. | Our new full-resolution residual network is a custom 3D adaptation, not a RED-CNN reproduction. |
| Lim et al., CVPR Workshops 2017, [EDSR](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w12/papers/Lim_Enhanced_Deep_Residual_CVPR_2017_paper.pdf) | Removes batch normalization in image restoration and uses residual blocks/scaling. | Evidence concerns super-resolution and batch normalization. Removing GroupNorm from our CT network is a hypothesis requiring an ablation. |
| Chen et al., ECCV 2022, [NAFNet paper](https://arxiv.org/abs/2204.04676), [official code](https://github.com/megvii-research/NAFNet) | Shows a relatively simple restoration architecture can perform strongly on natural-image denoising/deblurring. | SIDD denoising and GoPro deblurring scores do not establish CT performance. No NAFNet reproduction is included in this study. |
| Zamir et al., CVPR 2022, [Restormer paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Zamir_Restormer_Efficient_Transformer_for_High-Resolution_Image_Restoration_CVPR_2022_paper.pdf) | Demonstrates efficient transformer restoration across several image tasks. | Published natural-image results do not establish an 80% CT MAE reduction. Transformer adaptation would add training and implementation variables. |

## Implemented hypotheses

1. **Normalization ablation** — retain the 16/32/64 residual U-Net topology and
   replace GroupNorm with Identity. GroupNorm uses spatial feature statistics,
   so patch composition could influence restoration. This is an inference from
   the code and restoration literature, not a diagnosed defect.
2. **Full-resolution residual network** — eight 16-channel residual blocks,
   residual scale 0.1, and an input/output skip. No spatial downsampling or feature
   normalization. This tests restoration without pooling/interpolation. It is
   inspired by residual restoration work, with independent 3D implementation.

Both candidates start with fresh weights and use L1, AdamW at 1e-4,
100 epochs × 200 steps, training patches 64×128×128, and inference patches
64×160×160 with 50% overlap. The candidates change architecture while retaining
the established training protocol. A final-epoch training patch MAE cannot
substitute for full-volume validation.

## Run the automated study

On DGX, from the project checkout:

```bash
git pull --ff-only origin main
LDCT_STUDY=restoration LDCT_GPU=auto LDCT_AUTO_HOURS=12 bash scripts/start_ldct_auto.sh
```

The queue uses `~/raid/Clara/ldct_work/overnight_runs/restoration_auto_v1`.
It evaluates the original 16-channel baseline, then trains and evaluates
`plain_unet3d` and `fullres_resnet3d` on the frozen eight-patient validation
cohort. Read `comparison.txt` and `status.json` for results.
Rerunning the same launcher resumes the same queue/checkpoints. A partial epoch
restarts from its saved weights at that epoch's beginning. SIGTERM/error stops
the queue and records the interruption. It does not automatically override a
server termination policy.

## Interpretation

80% is an experimental target, without a published guarantee for this cohort.
If the architecture study also plateaus, the next diagnosis should quantify
train-pair overfitting and signed HU bias on training data, alongside acquisition
provenance and alignment review. Gradient-based weighting alone has already
shown negligible whole-volume improvement.

Checkpoint selection remains validation patch PSNR for comparability. This
differs from the cohort MAE target and may not select the minimum full-volume
MAE checkpoint. Candidate selection uses full-volume validation MAE.

The seven-patient test set has already been inspected in the earlier project.
This study uses validation only. Future independent performance claims require
explicit accounting for this history and preferably a fresh external cohort.
