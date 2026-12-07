"""Prompted SAM-Med3D inference for CT volumes.

The optional dependencies and checkpoint are deliberately loaded only when
this engine is requested; the existing TensorFlow 2D classifier remains usable
without installing the 3D stack.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import SimpleITK as sitk


class SAMMed3DEngine:
    """Run one positive-point SAM-Med3D segmentation on a 3D CT volume."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        target_spacing: float = 1.5,
        roi_size: int = 128,
        hu_clip: tuple[float, float] = (-1000.0, 1000.0),
    ) -> None:
        checkpoint = Path(checkpoint_path).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(
                "SAM-Med3D checkpoint not found. Set SAM_MED3D_CHECKPOINT to "
                f"the downloaded .pth file. Checked: {checkpoint}"
            )

        try:
            import torch
            import torch.nn.functional as torch_functional
            import torchio as tio
            import medim
        except ImportError as error:
            raise RuntimeError(
                "SAM-Med3D dependencies are missing. Install the optional "
                "requirements from requirements-sammed3d.txt in a compatible "
                "Python 3.10 environment."
            ) from error

        self.torch = torch
        self.functional = torch_functional
        self.tio = tio
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.target_spacing = float(target_spacing)
        self.roi_size = int(roi_size)
        self.hu_clip = hu_clip

        self.model = medim.create_model(
            "SAM-Med3D",
            pretrained=True,
            checkpoint_path=str(checkpoint),
        )
        self.model = self.model.to(self.device).eval()

    @staticmethod
    def _sitk_affine_ras(image: sitk.Image) -> np.ndarray:
        """Build a RAS affine from SimpleITK's LPS physical coordinates."""
        direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
        spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
        origin = np.asarray(image.GetOrigin(), dtype=np.float64)

        affine_lps = np.eye(4, dtype=np.float64)
        affine_lps[:3, :3] = direction @ np.diag(spacing)
        affine_lps[:3, 3] = origin
        lps_to_ras = np.diag([-1.0, -1.0, 1.0, 1.0])
        return lps_to_ras @ affine_lps

    def _prepare_roi(
        self,
        image: sitk.Image,
        prompt_index_zyx: tuple[int, int, int],
    ):
        torch = self.torch
        tio = self.tio

        volume_zyx = sitk.GetArrayFromImage(image).astype(np.float32, copy=False)
        if volume_zyx.ndim != 3:
            raise ValueError("SAM-Med3D requires a scalar 3D CT volume.")

        z, y, x = (int(value) for value in prompt_index_zyx)
        depth, height, width = volume_zyx.shape
        if not (0 <= z < depth and 0 <= y < height and 0 <= x < width):
            raise ValueError(
                f"Prompt voxel {(z, y, x)} is outside volume shape {volume_zyx.shape}."
            )

        lower, upper = self.hu_clip
        volume_zyx = np.clip(volume_zyx, lower, upper)
        volume_xyz = np.ascontiguousarray(volume_zyx.transpose(2, 1, 0))
        image_tensor = torch.from_numpy(volume_xyz).unsqueeze(0)
        affine = self._sitk_affine_ras(image)

        prompt_xyz = np.zeros_like(volume_xyz, dtype=np.uint8)
        prompt_xyz[x, y, z] = 1
        prompt_tensor = torch.from_numpy(prompt_xyz).unsqueeze(0)

        original_image = tio.ScalarImage(tensor=image_tensor, affine=affine)
        subject = tio.Subject(
            image=original_image,
            prompt=tio.LabelMap(tensor=prompt_tensor, affine=affine),
        )
        subject = tio.Resample((self.target_spacing,) * 3)(subject)
        subject = tio.ToCanonical()(subject)
        subject = tio.CropOrPad(
            target_shape=(self.roi_size,) * 3,
            mask_name="prompt",
        )(subject)

        # The paper's public validation code uses Z-normalization. Here the
        # foreground mask excludes outside air while retaining lung tissue.
        subject = tio.ZNormalization(masking_method=lambda data: data > lower + 50)(subject)

        prompt_lps = image.TransformIndexToPhysicalPoint((x, y, z))
        prompt_ras = np.asarray([-prompt_lps[0], -prompt_lps[1], prompt_lps[2], 1.0])
        prompt_roi_xyz = np.linalg.inv(subject.image.affine) @ prompt_ras
        point = np.rint(prompt_roi_xyz[:3]).astype(np.int64)
        if np.any(point < 0) or np.any(point >= self.roi_size):
            raise ValueError("Prompt point fell outside the preprocessed SAM-Med3D ROI.")

        roi_image = subject.image.data.unsqueeze(0).to(self.device)
        return original_image, subject, roi_image, point

    def segment(
        self,
        image: sitk.Image,
        prompt_index_zyx: tuple[int, int, int],
        threshold: float = 0.5,
    ) -> np.ndarray:
        """Return a binary mask in the input volume's original (z, y, x) grid.

        ``prompt_index_zyx`` is one positive voxel selected by the user.
        SAM-Med3D is a promptable segmentation model; this is not an
        automatic lung-nodule detector or a classification model.
        """
        torch = self.torch
        tio = self.tio
        original_image, subject, roi_image, point_xyz = self._prepare_roi(
            image, prompt_index_zyx
        )

        point_coords = torch.as_tensor(
            point_xyz.reshape(1, 1, 3), dtype=torch.float32, device=self.device
        )
        point_labels = torch.ones((1, 1), dtype=torch.long, device=self.device)
        previous_mask = torch.zeros(
            (1, 1, self.roi_size // 4, self.roi_size // 4, self.roi_size // 4),
            dtype=torch.float32,
            device=self.device,
        )

        with torch.inference_mode():
            image_embeddings = self.model.image_encoder(roi_image)
            sparse_embeddings, dense_embeddings = self.model.prompt_encoder(
                points=[point_coords, point_labels],
                boxes=None,
                masks=previous_mask,
            )
            low_res_masks, _ = self.model.mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=self.model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
            )
            mask_prob = self.functional.interpolate(
                low_res_masks,
                size=(self.roi_size,) * 3,
                mode="trilinear",
                align_corners=False,
            ).sigmoid()

        mask_xyz = (mask_prob[0, 0] >= float(threshold)).to(torch.uint8).cpu()
        roi_label = tio.LabelMap(
            tensor=mask_xyz.unsqueeze(0),
            affine=subject.image.affine,
        )
        restored = tio.Resample(original_image)(roi_label)
        mask_xyz_original = restored.data[0].numpy()
        mask_zyx = mask_xyz_original.transpose(2, 1, 0)

        expected_shape = sitk.GetArrayFromImage(image).shape
        if mask_zyx.shape != expected_shape:
            raise RuntimeError(
                "Restored mask grid does not match the source CT volume: "
                f"{mask_zyx.shape} vs {expected_shape}."
            )
        return (mask_zyx > 0).astype(np.uint8)
