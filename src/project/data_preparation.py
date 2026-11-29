from typing import TypedDict, Union
from pathlib import Path
import skimage.io as skio
import numpy as np
import pandas as pd
from tqdm import tqdm

class PatchMetadata(TypedDict):
    instance_id:str
    patch_id:Union[int, str]
    patch_size:int
    top_left_coord:int
    original_image_path:str

def create_patched_dataset(src, dst, dim=256, dry_run=False)->list[PatchMetadata]:
    """
    Create and save patches from full-res images

    Parameters
    ----------
    src: os.PathLike
        Path to the source directory containing images
    dst: os.PathLike
        Path to the destination to store the patches
    dry_run: bool
        Set to True if you dont want to make any write operations.
    
    Returns
    -----------
    rows: list[PatchMetadata]
        Metadata containing information about each patch
    """
    src, dst = Path(src), Path(dst)
    rows = []

    clean_images = src.glob("*/clean.png")
    for clean_path in tqdm(sorted(clean_images), desc="Cropping images and saving them"):
        pair_dir = clean_path.parent
        noisy_path = pair_dir / "noisy.png"
        instance_id, lum = pair_dir.name.rsplit("_", 1)

        clean, noisy = skio.imread(clean_path).astype(np.uint8), skio.imread(noisy_path).astype(np.uint8)
        assert clean.shape == noisy.shape, pair_dir.name

        out = dst / pair_dir.name
        if not dry_run:
            out.mkdir(parents=True, exist_ok=True)

        nh, nw = clean.shape[0] // dim, clean.shape[1] // dim
        # nh = min(nh, 20)
        # nw = min(nw, 20)
        for i in range(nh):
            for j in range(nw):
                k = i * nw + j
                y, x = i * dim, j * dim
                sl = (slice(y, y + dim), slice(x, x + dim))
                if not dry_run:
                    skio.imsave(out / f"{k:03d}_noisy.png", noisy[sl], check_contrast=False)
                    skio.imsave(out / f"{k:03d}_clean.png", clean[sl], check_contrast=False)
                rows.append(dict(pair_id=pair_dir.name, instance_id=instance_id,
                                 luminance=lum, patch_id=k, y=y, x=x,
                                 patch_size=dim, clean_src=str(clean_path),
                                 noisy_src=str(noisy_path)))
    if not dry_run:
        # save to file
        pd.DataFrame(rows).to_csv(dst / "metadata.csv")
    return rows


if __name__=="__main__":
    # full images
    uncropped_dataset_dir = "/u2/users/piz693/SIDD-small/SRGB"
    source_dataset = "/u2/users/piz693/SIDD-small/SRGB/train/separated"
    target_dataset = "/u2/users/piz693/SIDD-small/SRGB/train/cropped_40"

    metadata = create_patched_dataset(source_dataset, target_dataset, dim=40, dry_run=False)