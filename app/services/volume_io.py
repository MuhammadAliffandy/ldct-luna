"""DICOM and MetaImage volume loading helpers for the 3D inference path."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

import numpy as np
import SimpleITK as sitk


@dataclass(frozen=True)
class DicomSeries:
    uid: str
    description: str
    file_count: int
    directory: str


def discover_dicom_series(directory: str | Path) -> list[DicomSeries]:
    """List readable DICOM series in a directory without loading full pixels."""
    root = str(Path(directory).expanduser().resolve())
    if not Path(root).is_dir():
        raise NotADirectoryError(f"DICOM folder not found: {root}")

    series = []
    for current_root, _, _ in os.walk(root):
        series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(current_root) or []
        for uid in series_ids:
            filenames = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(current_root, uid)
            description = ""
            if filenames:
                reader = sitk.ImageFileReader()
                reader.SetFileName(filenames[0])
                reader.LoadPrivateTagsOn()
                reader.ReadImageInformation()
                if reader.HasMetaDataKey("0008|103e"):
                    description = reader.GetMetaData("0008|103e").strip()
            series.append(
                DicomSeries(
                    uid,
                    description or "(no series description)",
                    len(filenames),
                    current_root,
                )
            )
    return series


def read_dicom_series(directory: str | Path, series_uid: str) -> sitk.Image:
    """Read one DICOM series into a geometry-preserving 3D SimpleITK image."""
    root = str(Path(directory).expanduser().resolve())
    filenames = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(root, series_uid)
    if not filenames:
        raise ValueError(f"No DICOM instances found for series {series_uid}")

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(filenames)
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.LoadPrivateTagsOn()
    image = reader.Execute()
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(
            "Selected DICOM series is not a scalar 3D volume. "
            "Choose a reconstructed CT image series, not projection data."
        )
    if len(image.GetSize()) != 3 or min(image.GetSize()) < 2:
        raise ValueError("Selected DICOM series does not contain a 3D stack of slices.")
    return image


def read_metaimage_volume(path: str | Path) -> sitk.Image:
    """Read an .mhd/.mha volume while retaining its physical geometry."""
    image = sitk.ReadImage(str(Path(path).expanduser().resolve()))
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Expected a scalar 3D .mhd/.mha CT volume.")
    return image


def volume_array_zyx(image: sitk.Image) -> np.ndarray:
    """Return voxel data in SimpleITK's NumPy order (z, y, x)."""
    return sitk.GetArrayFromImage(image)


def hu_window_uint8(
    image_2d: np.ndarray,
    center: float = -600.0,
    width: float = 1500.0,
) -> np.ndarray:
    """Convert a HU slice to an 8-bit lung-window view."""
    lower = center - width / 2.0
    upper = center + width / 2.0
    clipped = np.clip(image_2d.astype(np.float32), lower, upper)
    return np.round((clipped - lower) * (255.0 / width)).astype(np.uint8)


def mask_nifti_bytes(mask_zyx: np.ndarray, reference: sitk.Image) -> bytes:
    """Serialize a binary mask as NIfTI with the source volume's geometry."""
    import tempfile

    mask_image = sitk.GetImageFromArray(mask_zyx.astype(np.uint8, copy=False))
    mask_image.CopyInformation(reference)
    with tempfile.TemporaryDirectory(prefix="ldct-mask-") as temporary_directory:
        output_path = Path(temporary_directory) / "sam_med3d_mask.nii.gz"
        sitk.WriteImage(mask_image, str(output_path), useCompression=True)
        return output_path.read_bytes()
