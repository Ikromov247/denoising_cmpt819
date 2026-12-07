"""
# all commands run so far. 
# optimize lr
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Optimize lr" --seed 0 --splitseed 0 --lr 0.01 --depth 17 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run9.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Optimize lr" --seed 0 --splitseed 0 --lr 0.001 --depth 17 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run1.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Optimize lr" --seed 0 --splitseed 0 --lr 0.005 --depth 17 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run2.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Optimize lr" --seed 0 --splitseed 0 --lr 0.0005 --depth 17 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run3.log 2>&1 &

# learning rate was too low here, discard
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Optimize depth" --seed 0 --splitseed 0 --lr 0.0005 --depth 1 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run8.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Optimize depth" --seed 0 --splitseed 0 --lr 0.0005 --depth 5 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run4.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Optimize depth" --seed 0 --splitseed 0 --lr 0.0005 --depth 10 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run5.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Optimize depth" --seed 0 --splitseed 0 --lr 0.0005 --depth 14 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run6.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Optimize depth" --seed 0 --splitseed 0 --lr 0.0005 --depth 21 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run7.log 2>&1 &

# optimize depth, for real this time
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Optimize depth" --seed 0 --splitseed 0 --lr 0.005 --depth 5 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run10.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Optimize depth" --seed 0 --splitseed 0 --lr 0.005 --depth 10 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run11.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Optimize depth" --seed 0 --splitseed 0 --lr 0.005 --depth 14 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run12.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Optimize depth" --seed 0 --splitseed 0 --lr 0.005 --depth 21 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run13.log 2>&1 &

# optimize depth with a higher lr
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Optimize depth" --seed 0 --splitseed 0 --lr 0.01 --depth 5 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run14.log 2>&1 &

# Repeat experiment above with different seeds
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Repeat experiment" --seed 42 --splitseed 0 --lr 0.01 --depth 5 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run15.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Repeat experiment" --seed 67 --splitseed 0 --lr 0.01 --depth 5 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run16.log 2>&1 &


# noisy runs
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Synthetic noise" --seed 0 --splitseed 0 --lr 0.01 --depth 5 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 --syntheticnoise --sigma 15 > run_logs/fake.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Synthetic noise" --seed 0 --splitseed 0 --lr 0.01 --depth 5 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 --syntheticnoise --sigma 25 > run_logs/fake2.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Synthetic noise" --seed 0 --splitseed 0 --lr 0.01 --depth 5 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 --syntheticnoise --sigma 50 > run_logs/fake3.log 2>&1 &

export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Synthetic noise" --seed 0 --splitseed 0 --lr 0.005 --depth 5 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 --syntheticnoise --sigma 15 > run_logs/fake3.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Synthetic noise" --seed 0 --splitseed 0 --lr 0.005 --depth 5 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 --syntheticnoise --sigma 25 > run_logs/fake3.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Synthetic noise" --seed 0 --splitseed 0 --lr 0.005 --depth 5 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 --syntheticnoise --sigma 50 > run_logs/fake3.log 2>&1 &

# different split seed on best config
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Different split seed" --seed 0 --splitseed 42 --lr 0.01 --depth 5 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run_logs/run17.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Different split seed" --seed 0 --splitseed 67 --lr 0.01 --depth 5 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run_logs/run18.log 2>&1 &

# ------------------------------------------------------------------
# all runs above it are invalidated 

# rerun some configs because we had potential leakages. Also splitseed and seed were same in implementation . 
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Split by scene instead of instance" --seed 0 --splitseed 0 --lr 0.01 --depth 5 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run_logs/run19.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Split by scene instead of instance" --seed 0 --splitseed 0 --lr 0.01 --depth 10 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run_logs/run20.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Split by scene instead of instance" --seed 0 --splitseed 0 --lr 0.01 --depth 15 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run_logs/run21.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Split by scene instead of instance" --seed 0 --splitseed 0 --lr 0.01 --depth 17 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run_logs/run22.log 2>&1 &

# seed tests
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Repeat top 3 configs with different seeds" --seed 42 --splitseed 0 --lr 0.01 --depth 5 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run_logs/run23.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Repeat top 3 configs with different seeds" --seed 67 --splitseed 0 --lr 0.01 --depth 5 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run_logs/run24.log 2>&1 &

export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Repeat top 3 configs with different seeds" --seed 42 --splitseed 0 --lr 0.01 --depth 10 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run_logs/run25.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Repeat top 3 configs with different seeds" --seed 67 --splitseed 0 --lr 0.01 --depth 10 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run_logs/run26.log 2>&1 &

export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Repeat top 3 configs with different seeds" --seed 42 --splitseed 0 --lr 0.01 --depth 3 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run_logs/run27.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Repeat top 3 configs with different seeds" --seed 67 --splitseed 0 --lr 0.01 --depth 3 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run_logs/run28.log 2>&1 &


export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Synthetic noise on best" --seed 0 --splitseed 0 --lr 0.01 --depth 3 --syntheticnoise --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run_logs/fake4.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Synthetic noise on best" --seed 0 --splitseed 0 --lr 0.01 --depth 5 --syntheticnoise --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run_logs/fake5.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Synthetic noise on best" --seed 0 --splitseed 0 --lr 0.01 --depth 10 --syntheticnoise --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run_logs/fake6.log 2>&1 &

# repeat of depth 3 and 5 because their initial best_psnr was +-1 of each other (30.45 vs 29.49)
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Synthetic noise on best" --seed 42 --splitseed 0 --lr 0.01 --depth 3 --syntheticnoise --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run_logs/fake7.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Synthetic noise on best" --seed 67 --splitseed 0 --lr 0.01 --depth 3 --syntheticnoise --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run_logs/fake8.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Synthetic noise on best" --seed 42 --splitseed 0 --lr 0.01 --depth 5 --syntheticnoise --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run_logs/fake9.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Synthetic noise on best" --seed 67 --splitseed 0 --lr 0.01 --depth 5 --syntheticnoise --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run_logs/fake10.log 2>&1 &

export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py --runname "Split by scene instead of instance" --seed 0 --splitseed 0 --lr 0.01 --depth 3 --featuremaps 256 --datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run_logs/runfmap256.log 2>&1 &
"""


import time
import logging
from functools import wraps
import argparse
from datetime import datetime
import json
import uuid
import fcntl
import os
import sys

import torch
import pandas as pd
from torch.utils.data import DataLoader

from src.project import (
    deepcnn,
    dataset,
    rng_state
)


TRAINING_RECORDS_PATH = "training_valid_records.jsonl"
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
        # lock file while writing to avoid concurrent writes 
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(record, ensure_ascii=False) + "\n") # jsonl format
        f.flush()
        os.fsync(f.fileno())
        fcntl.flock(f, fcntl.LOCK_UN)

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

    parser.add_argument("--runname", type=str)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--splitseed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--depth", type=int, default=7)
    parser.add_argument("--batchsize", type=int, default=64)
    parser.add_argument("--syntheticnoise", action="store_true")
    parser.add_argument("--sigma", type=int, default=0)
    parser.add_argument("--numepochs", type=int, default=50) # lr /10 at 60% and 80% of this
    parser.add_argument("--optimizer", type=str, default="adam") # adam|sgd
    parser.add_argument("--patchesperimage", type=int, default=1024) # training set only, val/test stay at 128
    parser.add_argument("--featuremaps", type=int, default=64)

    parser.add_argument("--datasetdir", type=str)
    # parser.add_argument("")
    args = parser.parse_args()

    run_id = str(uuid.uuid4())
    run_dir = f"weights/{run_id}"
    try:
        os.makedirs(run_dir)
    except FileExistsError:
        print("UUID4 collison???? In 2026?")
        print(f"restart the run with args {vars(args)}")
        sys.exit(1)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt=DATE_FORMAT,
        handlers=[
            logging.FileHandler(f"{run_dir}/run.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout), 
        ],
    )

    # turn on or off synthetic noise
    if args.syntheticnoise:
        is_synthetic_noise=True
    else:
        is_synthetic_noise=False
    
    batch_size=args.batchsize
    dataset_dir = args.datasetdir
    metadata_filename = "metadata.csv"

    # Instantiate a logger for the current module
    logger = logging.getLogger(__name__)
    logging.info(
        f"Started run {run_id} with arguments: {vars(args)}"
    )

    rng_state.init_rng(seed=args.seed)
    rng = rng_state.get_rng()

    rng_state.init_split_rng(seed=args.splitseed)
    split_rng = rng_state.get_split_rng() # use for splitting the data (in Dataset, down here )
 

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
    

    """
    instance_id:str
    patch_id:Union[int, str]
    patch_size:int
    top_left_coord:int
    original_image_path:str
    """
    torch.manual_seed(args.seed)
    torch_rng = torch.Generator().manual_seed(args.seed)

    df = pd.read_csv(dataset_dir + "/" + metadata_filename, index_col=0)
    scenes = ['001', '002', '003', '004', '005', '006', '007', '008', '009', '010'] # df['instance_id'].str.split("_").apply(lambda x: x[1]).unique()
    instances = df['instance_id'].unique().to_numpy(dtype=object) #type: ignore

    scenes = split_rng.permutation(scenes)
    # randomize instances
    # instances = split_rng.permutation(instances)

    train_portion, test_portion, val_portion = 0.70, 0.15, 0.15

    train_idx = int(len(scenes) * train_portion) # 7
    test_idx = int(train_idx + len(scenes) * test_portion) # 8

    train_instances = scenes[:train_idx] # 0:7 (0,1,2,3,4,5,6)
    test_instances = scenes[train_idx:test_idx] #7:8 (7)
    val_instances = scenes[test_idx:] #8: (8, 9) val has more which is okay

    assert not (set(train_instances) & set(test_instances)
                or set(train_instances) & set(val_instances)
                or set(test_instances) & set(val_instances)), "Error in dataset split"

    # jsjiajkahdkufghlskadfhlsahdlkasjdhadslkjhkasdj .255 != 255.
    scale = lambda x: x / 255.0

    logger.info("Split the datasets")
    logger.info("Loading the dataset. It may take a while...")
    start_dataset_loading = time.time()

    train_dataset = dataset.CroppedDataset(
        dataset_dir, 
        dataset_dir + "/" + metadata_filename, 
        transform= scale,
        target_transform= scale,
        instances=train_instances,
        is_label_residual=False,
        synthetic_noise=is_synthetic_noise,
        patches_per_image=args.patchesperimage,
        train=True # augmentation + fresh synthetic noise
    )

    test_dataset = dataset.CroppedDataset(
        dataset_dir, 
        dataset_dir + "/" + metadata_filename, 
        transform= scale,
        target_transform= scale,
        instances=test_instances,
        is_label_residual=False,
        synthetic_noise=is_synthetic_noise
    )

    val_dataset = dataset.CroppedDataset(
        dataset_dir, 
        dataset_dir + "/" + metadata_filename, 
        transform= scale,
        target_transform= scale,
        instances=val_instances,
        is_label_residual=False,
        synthetic_noise=is_synthetic_noise
    )
    logger.info(f"Loading the dataset took {time.time() - start_dataset_loading} seconds. Surely gains are worth it")


    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=torch_rng)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    logger.info("Loaded the datasets")
    """
    We initialize the weights by the method in [34] and use SGD with
    weight decay of 0.0001, a momentum of 0.9 and a mini-batch
    size of 128. We train 50 epochs for our DnCNN models. The
    learning rate was decayed exponentially from 1e − 1 to 1e − 4
    for the 50 epochs.
    """
    lr = args.lr
    feature_maps = args.featuremaps
    NUM_EPOCHS = args.numepochs
    OPTIMIZER_NAME = args.optimizer
    WEIGHT_DECAY = 1e-4
    MOMENTUM = 0.9
    CRITERION = torch.nn.MSELoss()

    model = deepcnn.DnCNN(feature_maps, depth=args.depth)

    start = datetime.now()
    
    logger.info(f"Started training, with run id {run_id}")
    model, train_loss, val_loss, run_psnr, best_psnr, best_epoch = deepcnn.train_dncnn(
        model,
        run_id=run_id,
        run_dir=run_dir,
        training_loader=train_dataloader,
        validation_loader=val_dataloader,
        lr=lr,
        num_epochs=NUM_EPOCHS,
        optimizer_name=OPTIMIZER_NAME,
        weight_decay=WEIGHT_DECAY,
        momentum=MOMENTUM,
        logger=logger,
    )
    end = datetime.now()
    logger.info(f"Training ended after {(end-start).total_seconds() / 60} minutes (was ~35 minutes pre dataset caching)")

    test_pair_ids = test_dataset.metadata['instance_id'].str.split("_", n=2).str[1].unique().tolist()
    val_pair_ids = val_dataset.metadata['instance_id'].str.split("_", n=2).str[1].unique().tolist()
    
    record = {
        "run_name":args.runname,
        "id":run_id,
        "run_dir":run_dir,
        "start_time": start.strftime(DATE_FORMAT),
        "end_time": end.strftime(DATE_FORMAT),
        
        "synthetic_noise":is_synthetic_noise,

        "best_psnr":best_psnr,
        "best_epoch":best_epoch,
        "epochs":len(run_psnr), # epochs actually run (early stopping)
        "max_epochs":NUM_EPOCHS,
        "batch_size":batch_size,
        "optimizer":OPTIMIZER_NAME,
        "patches_per_image":args.patchesperimage,

        "lr":lr,
        "depth":args.depth,
        "feature_maps":feature_maps,
        "seed":args.seed,
        "data_split_seed":args.splitseed,

        "run_psnr":run_psnr,
        "train_loss": train_loss,
        "val_loss": val_loss,
        
        "test_pairs":test_pair_ids,
        "val_pairs":val_pair_ids
    }

    torch.save(model.state_dict(), f"{run_dir}/real_noise_model.pth")
    save_record(record, mode="train")
