from torch.utils.data import Dataset
import numpy as np
import pandas as pd
from pathlib import Path
import skimage.io as skio
from src.project import rng_state # single rng across files
from concurrent.futures import ThreadPoolExecutor

class CroppedDataset(Dataset):
    def __init__(
            self,
            dataset_dir:str, 
            metadata_path:str,
            instances:np.ndarray, 
            is_label_residual:bool=False, 
            transform=None,
            target_transform=None,
            patches_per_image=128,
            synthetic_noise=False,
            sigmas=(15, 25, 50),
            train=False
        ):
        """
        Parameters:
        ------------
        dataset_dir:str
            Directory containing cropped images
        metadata_path:str
            Path to the metadata file containing meta data about all patches
        is_label_residual:bool
            Whether the label is the noise residual (noisy_image - clean_image)
        sigmas:tuple
            Gaussian noise levels to sample from when synthetic_noise=True (one per patch, blind setting)
        train:bool
            If True: random flip/rot90 augmentation, and synthetic noise is re-drawn on every access.
            If False: no augmentation, synthetic noise is drawn once (fixed, reproducible val/test).
        """
        self.train = train
        self.synthetic_noise = synthetic_noise
        self.sigmas = np.asarray(sigmas, dtype=np.float32)
        self.dataset_dir = Path(dataset_dir)
        metadata = pd.read_csv(metadata_path, index_col=0)
        # reset index so .loc works in __getitem__
        metadata = metadata[metadata['instance_id'].str.split("_", n=2).str[1].isin(instances)]
        # metadata = metadata[metadata['instance_id'].isin(instances)]
        # TEMP: limit metadata to 128 patches per image
        metadata = (
            metadata.sample(frac=1, random_state=rng_state.get_split_rng()).groupby("pair_id").head(patches_per_image)
        )
        self.metadata = metadata.reset_index()

        # load upfront to remove decoding bottleneck
        image_paths = [
            (
                self.dataset_dir / row.pair_id, #type:ignore # pair_id dir 
                f"{row.patch_id:03d}" # patch_id: patchid_{noisy,clean}.png
            ) for row in self.metadata.itertuples()
        ]
        with ThreadPoolExecutor(max_workers=4) as ex: # there are 64 cores in ada1 cpu. workers * concurrent_jobs <= ncores
            # synthetic training adds its own noise, so real noisy patches are not needed
            self.noisy_images = None if (synthetic_noise and train) else np.stack(
                list(
                    ex.map(
                        lambda x: skio.imread(x[0] / f"{x[1]}_noisy.png"),
                        image_paths
                    )
                )
            )
            self.clean_images = np.stack(
                list(
                    ex.map(
                        lambda x: skio.imread(x[0] / f"{x[1]}_clean.png"), 
                        image_paths
                    )
                )
            )
        
        if synthetic_noise and not train:
            # val/test: noise is drawn once so evaluation is fixed and reproducible
            # (train: noise is added on the fly in __getitem__)
            # convert to float32 for this
            # so synthetic noise runs need more memory
            rng = rng_state.get_split_rng()
            self.clean_images = self.clean_images.astype(np.float32)
            sigmas = rng.choice(self.sigmas, size=self.clean_images.shape[0])
            # different sigma for each image (blind noise setting)
            self.noisy_images = self.clean_images + rng.standard_normal(self.clean_images.shape, dtype=np.float32) * sigmas[:, None, None, None] # memory intensive step
            self.noisy_images = np.clip(self.noisy_images, 0.0, 255.0) # added gaussian noise can increase pixel intensities to above 255

        self.is_label_residual = is_label_residual
        self.transform = transform
        self.target_transform = target_transform


    def __len__(self):
        return self.metadata.shape[0]

    def __getitem__(self, idx):
        label = self.clean_images[idx].astype(np.float32)

        if self.train:
            rng = rng_state.get_rng() # training randomness follows --seed
            if self.synthetic_noise:
                # fresh noise every time the patch is seen
                sigma = rng.choice(self.sigmas)
                noisy = np.clip(label + rng.standard_normal(label.shape, dtype=np.float32) * sigma, 0.0, 255.0)
            else:
                noisy = self.noisy_images[idx].astype(np.float32)
            # same random flip/rotation for noisy and clean
            k = int(rng.integers(4))
            noisy, label = np.rot90(noisy, k), np.rot90(label, k)
            if rng.random() < 0.5:
                noisy, label = noisy[:, ::-1], label[:, ::-1]
            noisy, label = np.ascontiguousarray(noisy), np.ascontiguousarray(label)
        else:
            noisy = self.noisy_images[idx].astype(np.float32)

        # old code, introduces bottleneck. Kept for reference
        # row = self.metadata.iloc[idx]
        # pair_id = row['pair_id']
        # patch_id = f"{row['patch_id']:03d}"

        # noisy = skio.imread((self.dataset_dir / pair_id ) / f"{patch_id}_noisy.png").astype(np.float32)  # type: ignore
        # label = skio.imread((self.dataset_dir / pair_id ) / f"{patch_id}_clean.png").astype(np.float32)  # type: ignore
        
        if self.is_label_residual:
            # set noise residual as label
            label -= noisy
        
        if self.transform:
            noisy = self.transform(noisy)
        if self.target_transform:
            label = self.target_transform(label)
        return np.permute_dims(noisy, (2, 0, 1)), np.permute_dims(label, (2, 0, 1))
