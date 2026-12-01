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

from src.project import classic_methods, deepcnn, metrics, rng_state, dataset

# this model will be the basis for all trials
best_synthetic_model_runid = "9c682374-fff6-4097-ab05-083b2e04a54c" # seed 0, splitseed 0
best_real_noise_model_runid = "27f8a2d3-2b60-43a3-86b8-a85c0f4af109" # seed 0, splitseed 0
weight_name = "real_noise_model.pth" # legacy name, doesn't actually mean it was trained on real noise

TRAINING_RECORDS_PATH = "training_valid_records.jsonl"
TESTING_RECORDS_PATH = "testing_records.jsonl"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

dataset_dir = "/u2/users/piz693/SIDD-small/SRGB/train/cropped_40"
metadata_filename = "metadata.csv"
scale = lambda x: x / 255.0

def save_record(record, mode="test"):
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

def read_records(mode="test"):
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


def load_model(model_path, depth=3):
    # load trained model
    model = deepcnn.DnCNN(depth) # should match depth of loading model
    state_dict = torch.load(model_path, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model

def load_dataset(instances, is_synthetic_noise):
    return dataset.CroppedDataset(
        dataset_dir, 
        dataset_dir + "/" + metadata_filename, 
        transform= scale,
        target_transform= scale,
        instances=instances,
        is_label_residual=False,
        synthetic_noise=is_synthetic_noise
    )

"""
Trial 1: All methods tested on SIDD’s ground truth images with Gaussian noise added (σ=15, 25, 50).
This trial shows the baseline performance of our methods.
"""
def trial_one(base_run_id, data_seed):
    # use this to generate splits
    rng_state.init_split_rng(data_seed)
    split_rng = rng_state.get_split_rng()

    # read base run
    base_record = [record for record in read_records() if record['id'] == base_run_id][0]

    model_path = os.path.join(
        "weights", base_run_id, weight_name
    )
    model = load_model(model_path)

    # load dataset
    test_dataset = load_dataset(
        base_record['test_instances'],
        is_synthetic_noise=True
    )
    


    pass
"""
Trial 2: All methods tested on SIDD’s test set with real noise. This measures how well our methods
perform on real noise.
"""

"""
Trial 3: Rank all algorithms in order of complexity and plot their performance on data with synthetic noise.
Trial 3 will produce new data: runtime and memory usage.
"""


def main():
    parser = argparse.ArgumentParser("Train a DnCNN model")

    parser.add_argument("--runname", type=str)
    parser.add_argument("--splitseed", type=int, default=0)
    parser.add_argument("--depth", type=int, default=7)
    parser.add_argument("--batchsize", type=int, default=64)
    parser.add_argument("--trial", type=int, required=True) # 1,2,3

    parser.add_argument("--datasetdir", type=str)
    # parser.add_argument("")
    args = parser.parse_args()

    trial_number=args.trial
    run_id = str(uuid.uuid4())
    run_dir = f"trials_{trial_number}/{run_id}"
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
