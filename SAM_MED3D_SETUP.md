# SAM-Med3D 3D DICOM path

For the current TCIA data without verified voxel masks, the primary training
experiment is [paired 3D denoising](TCIA_LDCT_WORKFLOW.md). SAM-Med3D remains an
optional segmentation route once prompts and reviewed target masks are available.

The app keeps the existing 2D Mod-Seg-SE2 classifier/segmenter and adds a
separate SAM-Med3D path for promptable segmentation of a complete 3D CT volume.
SAM-Med3D does not provide the project's 2D classification output.

For the TCIA LDCT dataset on DGX H100, follow [DGX_LDCT_SETUP.md](DGX_LDCT_SETUP.md).
Its source root defaults to `~/raid/Clara/new_drive/LDCT_and_Projection_Data_Chest`.
This workflow inventories available reconstructed CT and possible labels before
preparing a supervised segmentation manifest.

## Install the optional model stack

Use Python 3.10 and install a PyTorch build that matches the machine's CUDA
runtime, then install the optional dependencies:

```bash
pip install -r requirements-sammed3d.txt
```

Download the SAM-Med3D-turbo checkpoint from the
[official SAM-Med3D repository](https://github.com/uni-medical/SAM-Med3D) and
set its local path in `.env`:

```dotenv
SAM_MED3D_CHECKPOINT=/absolute/path/to/sam_med3d_turbo.pth
```

The checkpoint is intentionally excluded from Git. The 3D path loads it only
when the user requests segmentation.

## LUNA16 pilot fine-tuning

`SAMMed3D_LUNA16_Pilot.ipynb` is a self-contained Google Colab pilot for the
LUNA16 files already in the project's Drive folder (`MyDrive/LUNA16`). It uses
`subset0.zip` and `annotations.csv`, converts the LUNA16 world-coordinate
annotations into spherical 3D pseudo-masks, and fine-tunes the official
SAM-Med3D training code for a short run. It downloads no TCIA files.

These masks are weak labels: LUNA16 supplies nodule centers and diameters, not
expert-drawn voxel boundaries. The resulting run is for validating the data
pipeline and trying the architecture; it is not a reliable segmentation
benchmark or a clinical model. The CT already present in this repository has no
matching row in the LUNA16 annotations file, so the notebook uses matching
scans from the Drive archive instead. Increase `MAX_CASES` only after the pilot
works, and keep checkpoint outputs on Drive if the Colab session may stop.

## Load a CT volume

Start Streamlit on the same machine that can read the dataset. In the
**3D DICOM volume · SAM-Med3D** panel, enter a patient/study directory; the
app searches its subdirectories for series, then lets you select and load one.
Choose a reconstructed CT image series such as low-dose or full-dose images.
Do not select projection series: DICOM-CT-PD projections are not a
conventional reconstructed CT volume for this workflow.

The loader retains DICOM physical spacing/orientation. The model path resamples
to 1.5 mm, canonicalizes and crops/pads around the selected prompt to a
128-cube ROI, applies CT clipping and Z-normalization, runs a positive-point
prompt, then restores the binary mask to the source volume grid. Select an
axial slice and X/Y voxel coordinates for the positive prompt. The output mask
can be downloaded as `.nii.gz` with the source geometry.

SAM-Med3D is promptable, so the selected point must be on the target structure.
The model does not automatically locate nodules, and this repository does not
yet have a 3D classification head or a task-specific LDCT nodule checkpoint.
Review masks before using them in research.
