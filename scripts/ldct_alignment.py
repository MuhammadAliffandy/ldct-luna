"""Conservative automated alignment screen for an exploratory TCIA pilot."""

import numpy as np
import SimpleITK as sitk


def correlation(a, b, mask):
    x, y = a[mask].astype(np.float64), b[mask].astype(np.float64)
    if x.size < 64 or x.std() < 5 or y.std() < 5:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def screen_alignment(low, full):
    def coarse(image):
        clipped = sitk.Clamp(sitk.Cast(image, sitk.sitkFloat32), lowerBound=-1000, upperBound=1000)
        smooth = sitk.SmoothingRecursiveGaussian(clipped, 1.5)
        spacing = (3., 3., 3.)
        size = [max(4, int(round((n-1)*s/3))+1) for n, s in zip(image.GetSize(), image.GetSpacing())]
        result = sitk.Resample(smooth, size, sitk.Transform(), sitk.sitkLinear, image.GetOrigin(),
                               spacing, image.GetDirection(), -1000, sitk.sitkFloat32)
        result = sitk.SmoothingRecursiveGaussian(result, 3.)
        return sitk.GetArrayFromImage(result)
    a, b = coarse(low), coarse(full)
    mask = (a > -900) | (b > -900)
    ncc = correlation(a, b, mask)
    aa, bb = a-a.mean(), b-b.mean()
    taper = np.ones_like(a)
    for axis, length in enumerate(a.shape):
        shape = [1, 1, 1]
        shape[axis] = length
        taper *= np.hanning(length).reshape(shape)
    cross = np.fft.fftn(aa*taper) * np.conj(np.fft.fftn(bb*taper))
    phase = np.fft.ifftn(cross / np.maximum(np.abs(cross), 1e-9)).real
    shift = np.array(np.unravel_index(np.argmax(phase), phase.shape), dtype=int)
    shift = np.where(shift > np.array(phase.shape)//2, shift-np.array(phase.shape), shift)
    regional = []
    for zs in np.array_split(np.arange(a.shape[0]), 4):
        for ys in np.array_split(np.arange(a.shape[1]), 2):
            for xs in np.array_split(np.arange(a.shape[2]), 2):
                region = np.ix_(zs, ys, xs)
                score = correlation(a[region], b[region], mask[region])
                if score is not None:
                    regional.append(score)
    fraction = float(np.mean(np.asarray(regional) >= 0.90)) if regional else 0.
    passed = bool(ncc is not None and ncc >= 0.97 and np.all(shift == 0) and len(regional) >= 8 and fraction >= 0.90)
    return {"method": "coarse_smoothed_ncc_phase_and_regional_screen_v1", "passed": passed,
            "global_ncc": ncc, "phase_shift_zyx_coarse_voxels": shift.tolist(),
            "coarse_spacing_mm": 3., "regional_ncc": regional, "regional_fraction_ge_0_90": fraction,
            "thresholds": {"global_ncc_min": 0.97, "phase_shift": 0, "regional_count_min": 8, "regional_fraction_min": 0.90},
            "limitation": "Automated coarse structural screen only; not human review or proof of subvoxel/local registration. Exploratory research only."}
