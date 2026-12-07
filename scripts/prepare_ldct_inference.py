"""Export CT voxel previews and optionally download the official SAM-Med3D weights."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import urllib.request

import numpy as np
from PIL import Image, ImageDraw
import SimpleITK as sitk

CHECKPOINT_URL = "https://huggingface.co/blueyo0/SAM-Med3D/resolve/main/sam_med3d_turbo.pth"
CHECKPOINT_SHA256 = "899a46d04d3b70f723282ceb489149373558bf0aaba389a346f5ab57da5cdd3c"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_checkpoint(target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256(target) != CHECKPOINT_SHA256:
            raise ValueError(f"Checkpoint checksum mismatch at {target}; move it aside before retrying")
        print(f"Checkpoint already verified: {target}")
        return
    partial = target.with_suffix(".partial")
    with urllib.request.urlopen(CHECKPOINT_URL, timeout=60) as response, partial.open("wb") as handle:
        total = int(response.headers.get("Content-Length", "0"))
        received = 0
        last = time.monotonic()
        while chunk := response.read(1024 * 1024):
            handle.write(chunk)
            received += len(chunk)
            if time.monotonic() - last >= 5:
                fraction = f" ({received / total * 100:.1f}%)" if total else ""
                print(f"Checkpoint: {received / 1024**2:.1f} MiB{fraction}", flush=True)
                last = time.monotonic()
        if total and received != total:
            raise IOError(f"Incomplete checkpoint: {received}/{total} bytes")
    if sha256(partial) != CHECKPOINT_SHA256:
        raise ValueError("Downloaded checkpoint does not match the published SHA256; not loading it")
    partial.replace(target)
    print(f"Checkpoint SHA256 verified: {target}")


def lung_view(array):
    return np.rint(np.clip((array.astype(np.float32) + 1350) / 1500, 0, 1) * 255).astype(np.uint8)


def preview(image_path, output, slice_z=None):
    image = sitk.ReadImage(str(image_path))
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Expected one scalar 3D CT volume")
    array = sitk.GetArrayFromImage(image)
    output.mkdir(parents=True, exist_ok=True)
    info = {"image": str(image_path), "shape_zyx": list(array.shape),
            "spacing_xyz_mm": list(image.GetSpacing()), "origin_lps": list(image.GetOrigin()),
            "direction": list(image.GetDirection()), "point_order": "Z Y X (zero-based)",
            "display": "native voxel axes, no flips: X increases right; Y increases down; not a radiological orientation display"}
    (output / "volume_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    if slice_z is None:
        indices = np.unique(np.linspace(0, array.shape[0] - 1, min(16, array.shape[0])).astype(int))
        canvas = Image.new("RGB", (4 * 256, ((len(indices) + 3) // 4) * 282), "black")
        draw = ImageDraw.Draw(canvas)
        for i, z in enumerate(indices):
            tile = Image.fromarray(lung_view(array[z])).convert("RGB")
            tile.thumbnail((256, 256))
            x, y = (i % 4) * 256, (i // 4) * 282
            canvas.paste(tile, (x, y + 24))
            draw.text((x + 4, y + 4), f"Z={z} (thumbnail)", fill="white")
        path = output / "overview.png"
    else:
        if not 0 <= slice_z < array.shape[0]:
            raise ValueError(f"Z must be between 0 and {array.shape[0] - 1}")
        view = Image.fromarray(lung_view(array[slice_z])).convert("RGB")
        width, height = view.size
        margin = 40
        canvas = Image.new("RGB", (width + margin, height + margin), "black")
        canvas.paste(view, (margin, margin))
        draw = ImageDraw.Draw(canvas)
        draw.text((4, 4), f"Z={slice_z}; X right; Y down", fill="white")
        for x in range(0, width, 64):
            draw.text((x + margin, 24), str(x), fill="yellow")
            draw.line((x + margin, 36, x + margin, margin + height - 1), fill=(60, 60, 0))
        for y in range(0, height, 64):
            draw.text((0, y + margin), str(y), fill="yellow")
            draw.line((36, y + margin, margin + width - 1, y + margin), fill=(60, 60, 0))
        path = output / f"slice_z{slice_z:04d}.png"
    canvas.save(path)
    print(f"Preview saved: {path}")
    print("Select the actual target in a CT viewer. Sparse thumbnails do not locate or rule out nodules.")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path("~/raid/Clara/ldct_work"))
    parser.add_argument("--image", type=Path, help="Required when the manifest contains more than one CT")
    parser.add_argument("--slice", type=int, dest="slice_z", help="Export a full-size axial slice with voxel coordinates")
    parser.add_argument("--download-checkpoint", action="store_true")
    args = parser.parse_args()
    work = args.work_dir.expanduser().resolve()
    image = args.image.expanduser().resolve() if args.image else None
    if image is None:
        with (work / "training_manifest_template.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 1:
            parser.error("Specify --image when the manifest does not contain exactly one CT")
        image = Path(rows[0]["image"]).expanduser()
    preview(image, work / "preview", args.slice_z)
    if args.download_checkpoint:
        download_checkpoint(work / "checkpoints/sam_med3d_turbo.pth")


if __name__ == "__main__":
    main()
