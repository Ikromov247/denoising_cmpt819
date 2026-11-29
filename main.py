import time
import logging
from functools import wraps
import argparse

import torch
import pandas as pd
from torch.utils.data import DataLoader

from src.project import (
    deepcnn,
    dataset,
    rng_state
)
import os
from datetime import datetime
import json
import uuid

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

TRAINING_RECORDS_PATH = "training_records.jsonl"
TESTING_RECORDS_PATH = "testing_records.jsonl"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

def save_record(record, mode="train"):
    """
    dest:train|test
    """
    dest_file = None
    if mode=="train":
        dest_file = TRAINING_RECORDS_PATH
    elif mode=="test":
        dest_file = TESTING_RECORDS_PATH
    else:
        raise NameError(f"Wrong mode for records. {mode} passed but train or test expected")

    with open(dest_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n") # jsonl format
        f.flush()

def read_records(mode="train"):
    dest_file = None
    if mode=="train":
        dest_file = TRAINING_RECORDS_PATH
    elif mode=="test":
        dest_file = TESTING_RECORDS_PATH
    else:
        raise NameError(f"Wrong mode for records. {mode} passed but train or test expected")

    with open(dest_file, "r", encoding="utf-8") as f:
        return [
            json.loads(line) for line in f if line.strip()
        ]



if __name__=="__main__":
    # Configure the root logger
    parser = argparse.ArgumentParser("Train a DnCNN model")

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--depth", type=int, default=7)
    # parser.add_argument("")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        filename="app.log"
    )

    # Instantiate a logger for the current module
    logger = logging.getLogger(__name__)

    rng_state.init_rng(seed=args.seed)
    rng = rng_state.get_rng()

    def measure_time(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.perf_counter()
            result = func(*args, **kwargs)
            end_time = time.perf_counter()

            logger.debug(f"{func.__name__} ran in {end_time - start_time:.4f} seconds")
            
            return result
        return wrapper

    # data structure:
    # root/
    # |--instanceID_/
    # |---- patchID_{noisy,clean}.png
    # |---- patchID_{noisy,clean}.png
    # |---- patchID_{noisy,clean}.png
    # |---- patchID_{noisy,clean}.png
    # |---- patchID_{noisy,clean}.png
    dataset_dir = "/u2/users/piz693/SIDD-small/SRGB/train/cropped_40"
    metadata_filename = "metadata.csv"

    """
    instance_id:str
    patch_id:Union[int, str]
    patch_size:int
    top_left_coord:int
    original_image_path:str
    """
    torch.manual_seed(args.seed)
    torch_rng = torch.Generator().manual_seed(args.seed)

    df = pd.read_csv("/u2/users/piz693/SIDD-small/SRGB/train/cropped_40/metadata.csv", index_col=0)
    instances = df['instance_id'].unique()

    # randomize instances
    rng.shuffle(instances)

    train_portion, test_portion, val_portion = 0.70, 0.15, 0.15

    train_idx = int(len(instances) * train_portion)
    test_idx = int(train_idx + len(instances) * test_portion)

    train_instances = instances[:train_idx]
    test_instances = instances[train_idx:test_idx]
    val_instances = instances[test_idx:]

    assert not (set(train_instances) & set(test_instances)
                or set(train_instances) & set(val_instances)
                or set(test_instances) & set(val_instances)), "Error in dataset split"

    scale = lambda x: x / 255.0

    train_dataset = dataset.CroppedDataset(
        dataset_dir, 
        dataset_dir + "/" + metadata_filename, 
        transform= scale,
        target_transform= scale,
        instances=train_instances,
        is_label_residual=False
    )

    test_dataset = dataset.CroppedDataset(
        dataset_dir, 
        dataset_dir + "/" + metadata_filename, 
        transform= scale,
        target_transform= scale,
        instances=test_instances,
        is_label_residual=False
    )

    val_dataset = dataset.CroppedDataset(
        dataset_dir, 
        dataset_dir + "/" + metadata_filename, 
        # jsjiajkahdkufghlskadfhlsahdlkasjdhadslkjhkasdj .255 != 255.
        transform= scale,
        target_transform= scale,
        instances=val_instances,
        is_label_residual=False
    )


    train_dataloader = DataLoader(train_dataset, batch_size=64, shuffle=True, generator=torch_rng)
    test_dataloader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    val_dataloader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    """
    We initialize the weights by the method in [34] and use SGD with
    weight decay of 0.0001, a momentum of 0.9 and a mini-batch
    size of 128. We train 50 epochs for our DnCNN models. The
    learning rate was decayed exponentially from 1e − 1 to 1e − 4
    for the 50 epochs.
    """
    lr = args.lr

    NUM_EPOCHS = 50
    OPTIMIZER_NAME = "sgd"
    WEIGHT_DECAY = 1e-4
    MOMENTUM = 0.9
    CRITERION = torch.nn.MSELoss()

    model = deepcnn.DnCNN(depth=args.depth)

    start = datetime.now()
    run_id = str(uuid.uuid4())
    logger.info(f"Started training, with run id {run_id}")
    model, train_loss, val_loss, best_val, best_epoch = deepcnn.train_dncnn(
        model, 
        run_id=run_id,
        training_loader=train_dataloader,
        validation_loader=val_dataloader,
        lr=lr,
        num_epochs=NUM_EPOCHS,
        optimizer_name=OPTIMIZER_NAME,
        weight_decay=WEIGHT_DECAY,
        momentum=MOMENTUM,
    )
    end = datetime.now()
    logger.info(f"Training ended after {end-start}")

    test_pair_ids = test_dataset.metadata['pair_id'].unique().tolist()
    val_pair_ids = val_dataset.metadata['pair_id'].unique().tolist()

    record = {
        "id":run_id,
        "start_time": start.strftime(DATE_FORMAT),
        "end_time": end.strftime(DATE_FORMAT),
        "best_val_loss":best_val,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "epochs":NUM_EPOCHS,
        "lr":lr,
        "depth":args.depth,
        "seed":args.seed,
        "test_pairs":test_pair_ids,

    }

    torch.save(model.state_dict(), f"{run_id}_real_noise_model_weights.pth")
    save_record(record, mode="train")
