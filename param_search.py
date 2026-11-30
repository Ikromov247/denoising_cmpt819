import os
import shutil
import subprocess

"""
export CUDA_VISIBLE_DEVICES=2 && nohup .venv/bin/python main.py 
--runname "Optimize lr" 
--seed 0 
--splitseed 0 
--lr 0.01 
--depth 17 
--datasetdir /u2/users/piz693/SIDD-small/SRGB/train/cropped_40 > run_.log 2>&1 &
"""

def main():
    lr = [
        0.01, 0.05, 
        0.001, 0.005
    ]
    depth = [
        3, 5, 7, 
        11, 15, 17, 21, 25
    ]

    seeds = [0, 42, 67] # weight initialization
    split_seeds = [0, 42, 67] # dataset splitting

    noise_sigma = [15, 25, 50]

