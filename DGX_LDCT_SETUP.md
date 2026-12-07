# LDCT on DGX H100

The dataset-aligned primary training route is now
[TCIA paired 3D denoising](TCIA_LDCT_WORKFLOW.md). Use that workflow for the
current unmasked TCIA pilot. The segmentation sections below are optional and
require reviewed masks; they do not establish that TCIA provides nodule masks.

This is the primary workflow for the TCIA LDCT dataset on DGX. The LUNA16
Colab notebook remains a separate pilot. The source path below is transcribed
from the terminal screenshot and must be verified on DGX; this setup has not
connected to that machine or inspected its files.

## Environment and inventory

If the dataset is on an rclone Drive mount, follow the staging section below
before a full inventory. Repeated small DICOM header reads through the mount
can be slow.

From the project checkout on DGX, run:

```bash
bash scripts/setup_dgx_cpython.sh
conda activate ~/raid/Clara/envs/ldct-cpython

export LDCT_DATA_ROOT="$HOME/raid/Clara/new_drive/LDCT_and_Projection_Data_Chest"
export LDCT_WORK_ROOT="$HOME/raid/Clara/ldct_work"
test -d "$LDCT_DATA_ROOT"
df -h "$LDCT_DATA_ROOT"
findmnt -T "$LDCT_DATA_ROOT"

python -u scripts/dgx_ldct.py inventory \
  --root "$LDCT_DATA_ROOT" --output "$LDCT_WORK_ROOT"
```

`df` and `findmnt` identify the backing filesystem. A directory called
`new_drive` does not establish that this is Google Drive. If it is a remote
mount, stage the selected reconstructed image series on local DGX storage
before sustained training. Keep the output outside the source dataset.

The setup script explicitly selects a CPython 3.10 Conda build and installs
only the four preprocessing dependencies first. It puts the environment,
temporary files and its Conda package cache under the RAID project directory.
It checks the interpreter and imports before reporting success. It does not
replace the old `ldct-sammed3d` environment. Override `LDCT_ENV_PREFIX` or
`LDCT_RUNTIME_ROOT` if a different local storage location is needed.

On this DGX, the `python` command in the old environment reported `GraalVM`,
and pydicom's Pillow decoder import failed with `features` undefined. The
interpreter mismatch must be resolved before reinstalling compiled packages.
An environment name does not establish its Python implementation. Call the
new interpreter explicitly if shell aliases or path settings still select
GraalVM:

```bash
~/raid/Clara/envs/ldct-cpython/bin/python -I -u scripts/dgx_ldct.py inventory \
  --root ~/raid/Clara/ldct_local --output ~/raid/Clara/ldct_work
```

This bypasses shell aliases; `-I` also ignores inherited Python path settings.
Do not reuse binary packages copied from the GraalVM environment. Conda setup
on the actual DGX has not been executed from this workspace.

The inventory reads headers without pixels and skips explicit projection-series
folders such as `1-Low Dose Projections-81735`, `Full Dose Projections`, or
`projections`. Collection wrapper folders such as
`LDCT-and-Projection-data_v07_20260520_Chest` are traversed normally. It writes:

- `series.csv`: available series, patient, dose hints, kernel, slice counts,
  and size of unique DICOM instances scanned. Dose hints come from descriptions
  and may be unknown; inspect them before selecting cases.
- `inventory.json`: exact instance lists, deduplicated by SOP Instance UID.
- `label_candidates.txt`: filename matches and DICOM SEG files requiring review.
  A filename match does not establish that a mask exists or matches a CT.
- `read_errors.json`: inaccessible or unreadable files.
- `skipped_projection_directories.txt`: exact paths excluded by the filter.
- `symlink_directories.txt`: directory symlinks, which are not followed.

If `series` is zero, check `files_checked` and these diagnostic files before
concluding the data is absent. `read_errors` includes directory traversal errors.

Projection data can contain millions of instances and is excluded from the
segmentation path. Use `--include-projections` only for a complete header
inventory; it may take much longer. Inventory size is not a download completion
percentage, since missing instances cannot be counted without an expected list.

## Stage a small pilot from rclone Drive

The DGX mount reported `clara_drive:` at
`/raid/D13K48009/Clara/new_drive` with filesystem `fuse.rclone`. Use the existing
local rclone configuration; no token needs to be shared. This script needs the
same remote configuration and any relevant shared-drive options used by the
mount. If `clara_drive:` is unavailable in the current account, check
`rclone listremotes` and the mount's configuration path.

Stop the old inventory with Ctrl+C. From the repository, inspect the source
and destination, then select three nonempty low-dose image folders:

```bash
git pull origin main
rclone lsd clara_drive:LDCT_and_Projection_Data_Chest
mkdir -p ~/raid/Clara/ldct_local
findmnt -T ~/raid/Clara/ldct_local -o SOURCE,TARGET,FSTYPE
df -h ~/raid/Clara/ldct_local

python -u scripts/stage_ldct_rclone.py \
  --source clara_drive:LDCT_and_Projection_Data_Chest \
  --destination ~/raid/Clara/ldct_local --series-limit 3
```

The first run writes `staging_plan.json` with the selected paths, file counts and
total size. It lists directories and queries selected-folder sizes without
opening every image header. Folders are selected from recognizable
`Low Dose Images` names; actual SOP class and volume completeness are checked
later by the DICOM inventory/conversion. If repeated download wrappers exist,
point `--source` at a single desired download tree to avoid staging duplicate
copies. Filename discovery does not prove unique series or independent patients.

Review the plan and repeat with `--copy` to transfer:

```bash
python -u scripts/stage_ldct_rclone.py \
  --source clara_drive:LDCT_and_Projection_Data_Chest \
  --destination ~/raid/Clara/ldct_local --series-limit 3 --copy

python -u scripts/dgx_ldct.py inventory \
  --root ~/raid/Clara/ldct_local --output ~/raid/Clara/ldct_work
```

The destination must be outside the Drive mount. The script rejects FUSE
destinations and checks free space conservatively before copying. It uses
`rclone copy` with eight transfers and progress statistics every five seconds.
Transfer percentages/ETA apply to each selected folder, not the full dataset.
Rerunning uses rclone's size/time/hash comparison to skip identical files;
there is no guarantee of resuming a partially transferred individual file at
the exact byte offset. Source files are not modified. Initial copy still
depends on Drive/network speed, but subsequent header reads and training use
the staged files. Start with one to three series, then expand as needed.

See [rclone copy](https://rclone.org/commands/rclone_copy/) for comparison and
copy semantics. The local-backend smoke test covers directory discovery and
copying; performance and authentication on the DGX Drive remote are unverified.

## Convert the first available low-dose CT volumes

```bash
python -u scripts/dgx_ldct.py convert \
  --output "$LDCT_WORK_ROOT" --dose low --limit 5
```

This writes HU CT volumes under `images/`, retaining the original physical
geometry. It sorts slices by physical position and rejects duplicate positions,
irregular spacing, and orientation changes. These checks cannot prove that an
entire series was downloaded; compare the instance count with source metadata
before using a final dataset. Enhanced CT is listed but not automatically
converted. Failures are recorded in `conversion_errors.json`.

If no low-dose series are recognized, inspect `series.csv` before choosing
`--dose full` or `--dose all`. Use `--limit 0` to convert all eligible selected
series. The source files are read only. Reruns reuse existing converted images
and rewrite `training_manifest_template.csv`; keep reviewed labels in a separate
manifest file so rerunning conversion does not erase your edits.

## Establish labels before training

The [TCIA collection](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/)
provides reconstructed CT images, projection data and clinical reports. Clinical
coordinates, diagnosis and a full-dose CT volume must not be treated as a
voxelwise segmentation mask. Low-dose reconstructions are available only for
some scanner cases. Pairing series requires matching reconstruction settings
and geometry, not just patient ID; this script does not assume automatic
low/full-dose pairs.

Copy `training_manifest_template.csv` to `training_manifest.csv`. For each
included row, fill `label` with the path to a reviewed binary NIfTI mask for
the chosen target (for example nodules). Image and label must share size,
spacing, origin and direction. Mask voxels must be 0/1 and contain foreground.
Use one consistent target across the manifest. DICOM SEG needs conversion and
geometry review before use as a NIfTI training label. Do not mix nodules and
whole-lung masks as one target.

The template assigns splits by patient ID to keep studies and dose variants of
one patient together. A small pilot can end up without validation cases; assign
at least one separate patient to validation or convert more cases. With no
verified masks, run prompted inference and review/annotate masks first. Raw
model predictions are pseudo-labels, not independent expert annotations.

## Prompted inference and mask review

Install the GPU stack in the verified CPython environment before inference or
training, then verify that PyTorch can use CUDA:

```bash
conda activate ~/raid/Clara/envs/ldct-cpython
python -m pip install --no-cache-dir -r requirements-dgx.txt
nvidia-smi
python -c 'import platform, torch; print(platform.python_implementation(), torch.__version__, torch.cuda.is_available()); assert torch.cuda.is_available()'
```

For the one-volume pilot, export an overview and download the official turbo
checkpoint into persistent project storage:

```bash
~/raid/Clara/envs/ldct-cpython/bin/python -I -u scripts/prepare_ldct_inference.py \
  --work-dir ~/raid/Clara/ldct_work --download-checkpoint
```

The script selects the image from the conversion manifest only when exactly
one CT is present; otherwise pass `--image`. `preview/volume_info.json` records
the volume shape, geometry and coordinate convention. `preview/overview.png`
shows up to sixteen axial slices using a lung window. These sparse thumbnails
are for navigation; they do not locate or rule out nodules. Use a CT viewer for
target selection and review the adjacent slices.

To export a particular native-resolution slice, rerun with `--slice Z` using an
actual slice index. It writes a coordinate grid in `preview/slice_zXXXX.png`.
The image is displayed in native voxel order, with X increasing right and Y
down; no radiological left/right convention is implied. Slice indices start
at zero and prompts use Z Y X. Do not treat thumbnail pixels or the preview's
40-pixel label margin as CT coordinates.

The checkpoint is about 402 MB and its SHA256 is checked against the published
Hugging Face file before the final `.pth` is created. Existing valid downloads
are reused. An interrupted `.partial` download restarts on the next run.
The downloader has mocked-network tests; the official weights and GPU inference
have not been downloaded or run on the DGX by this workspace.

Download `sam_med3d_turbo.pth` from the
[official checkpoint link](https://github.com/uni-medical/SAM-Med3D#-checkpoint).
Use actual local paths below. The positive point is given in voxel order Z Y X
and must lie inside the target structure, selected in a CT viewer.

```bash
python -u scripts/dgx_ldct.py infer \
  --image /absolute/path/to/converted_ct.nii.gz \
  --checkpoint /absolute/path/to/sam_med3d_turbo.pth \
  --point 120 256 256 \
  --mask-output /absolute/path/to/mask_for_review.nii.gz
```

The numbers above are illustrative, not coordinates from your CT. Review and
correct the predicted mask in a tool such as 3D Slicer before assigning it as a
training label. For multiple separate targets, annotate the full intended label;
a single prompted ROI prediction may not cover the entire volume.

## Single-GPU pilot fine-tuning

After image/mask pairs are reviewed:

```bash
CUDA_VISIBLE_DEVICES=0 python -u scripts/train_ldct_sammed3d.py \
  --manifest "$LDCT_WORK_ROOT/training_manifest.csv" \
  --checkpoint /absolute/path/to/sam_med3d_turbo.pth \
  --output "$LDCT_WORK_ROOT/runs/nodule_pilot" --epochs 5
```

This trains the SAM-Med3D mask decoder with the image and prompt encoders frozen,
one volume/ROI at a time on a single H100. It uses BF16, a positive prompt drawn
from the target mask, the same 1.5 mm / 128-cube preprocessing as the app, and
BCE plus Dice loss. It checks binary labels and image/mask geometry before each
sample, and refuses to train if labels or a separate validation patient are
missing. Very small targets can disappear at 1.5 mm; those cases need review.

Progress includes case counts and percentage per phase. `metrics.jsonl` records
train and validation losses and Dice. Dice measures the prompted ROI, not
whole-volume detection or automatic nodule finding. `latest.pth` permits
resuming at the next completed epoch; `best.pth` holds the highest validation
Dice. Repeat the training command with `--resume` to load `latest.pth`. The
`--epochs` value is the total target epoch count, not extra epochs. Checkpoints
are saved locally to the output path; choose persistent storage and back it up.
This is a small-data decoder pilot, not a reproduction of the full official
multi-click, full-model training recipe. GPU training has not been run on DGX.

Use the trained `best.pth` as `SAM_MED3D_CHECKPOINT` in the app after reviewing
validation predictions. Patient-level splits do not guarantee a clean
foundation-model benchmark: check the pretrained model's training datasets
before claiming an unseen test cohort.
