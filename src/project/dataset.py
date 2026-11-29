from torch.utils.data import Dataset
import numpy as np
import pandas as pd
from pathlib import Path
import skimage.io as skio
from project import rng_state # single rng across files


class CroppedDataset(Dataset):
    def __init__(
            self,
            dataset_dir:str, 
            metadata_path:str,
            instances:np.ndarray, 
            is_label_residual:bool=True, 
            transform=None,
            target_transform=None,
            patches_per_image=128,
            seed=67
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
        """
        self.dataset_dir = Path(dataset_dir)
        metadata = pd.read_csv(metadata_path, index_col=0)
        # reset index so .loc works in __getitem__
        metadata = metadata[metadata['instance_id'].isin(instances)]
        # TEMP: limit metadata to 128 patches per image
        metadata = (
            metadata.sample(frac=1, random_state=rng_state.get_rng()).groupby("pair_id").head(patches_per_image)
        )
        self.metadata = metadata.reset_index()
        self.is_label_residual = is_label_residual
        self.transform = transform
        self.target_transform = target_transform


    def __len__(self):
        return self.metadata.shape[0]

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        pair_id = row['pair_id']
        patch_id = f"{row['patch_id']:03d}"

        noisy = skio.imread((self.dataset_dir / pair_id ) / f"{patch_id}_noisy.png").astype(np.float32)  # type: ignore
        label = skio.imread((self.dataset_dir / pair_id ) / f"{patch_id}_clean.png").astype(np.float32)  # type: ignore
        
        if self.is_label_residual:
            # set noise residual as label
            label -= noisy
        
        if self.transform:
            noisy = self.transform(noisy)
        if self.target_transform:
            label = self.target_transform(label)
        return np.permute_dims(noisy, (2, 0, 1)), np.permute_dims(label, (2, 0, 1))
