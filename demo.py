"""
Demo: trials 1, 2 and 3 for all methods on the test scene.

Trial 1: Gaussian noise (sigma 15, 25, 50)  -> mean PSNR +- std, mean SSIM +- std
Trial 2: real SIDD noise                   -> mean PSNR +- std, mean SSIM +- std
Trial 3: speed                             -> milliseconds per 256x256 crop

Classical parameters are loaded from the best run (tuned on the validation set) 
Uses 1 random crop per test image by default to save time.
--cropsperimage 4 reproduces the full evaluation.

The DnCNN model weights are pretrained with best hyperparameters (tuned on the validation set)

Run from the project root:
.venv/bin/python demo.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per worker process, avoids oversubscription with the Pool
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import torch

from evaluate_trials import (CLASSICAL, CONDITIONS, DNCNN, _classical_task, load_dncnn, load_record,
                             make_noisy, pairs_in_scenes, psnr, run_classical, run_dncnn, sample_crops, ssim,
                             to_scenes)


def time_ms(fn, reps, sync=False, warmup=True):
    if warmup: fn()
    if sync: torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    if sync: torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1000


def main():
    parser = argparse.ArgumentParser("Demo: trials 1, 2, 3")
    parser.add_argument("--synthrun", default="357c67c2-4c91-4e0d-bf3a-c39f8357c13a")
    parser.add_argument("--realrun", default="aa3cd70f-b1f1-4627-9f63-ab09c1b0d9ad")
    parser.add_argument("--params", default="results/eval_20261205_175442/tuned_params.json",
                        help="tuned classical parameters from evaluate_trials.py")
    parser.add_argument("--cropsperimage", type=int, default=1)
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--images", type=int, default=None, help="only use the first N test images (faster demo on a busy machine)")
    args = parser.parse_args()

    t_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    best = json.loads(Path(args.params).read_text())
    records = {name: load_record(getattr(args, key)) for name, key in DNCNN.items()}
    test_pairs = pairs_in_scenes(to_scenes(records["DnCNN (real)"]["test_pairs"]))[:args.images]

    crops = sample_crops(test_pairs, args.cropsperimage, args.crop, seed=args.seed)
    noisy = make_noisy(crops, args.seed)
    print(f"loaded in {time.time() - t_start:.0f}s")
    print(f"{len(test_pairs)} test images, {len(crops)} crops of {args.crop}x{args.crop} | device {device}")

    # trials 1 and 2: quality
    rows = []
    with Pool(args.workers) as pool:
        for cond in CONDITIONS:
            for method in CLASSICAL:
                tasks = [(method, best[f"{method}|{cond}"], n, c["gt"]) for n, c in zip(noisy[cond], crops)]
                for c, (p, s) in zip(crops, pool.map(_classical_task, tasks, chunksize=2)):
                    rows.append(dict(pair_id=c["pair_id"], condition=str(cond), method=method, psnr=p, ssim=s))
    models = {name: load_dncnn(r, device) for name, r in records.items()}
    for name, model in models.items():
        for cond in CONDITIONS:
            for c, pred in zip(crops, run_dncnn(model, noisy[cond], device)):
                rows.append(dict(pair_id=c["pair_id"], condition=str(cond), method=name,
                                 psnr=psnr(pred, c["gt"]), ssim=ssim(pred, c["gt"])))
    for cond in CONDITIONS:
        for c, n in zip(crops, noisy[cond]):
            rows.append(dict(pair_id=c["pair_id"], condition=str(cond), method="No denoising",
                             psnr=psnr(n, c["gt"]), ssim=ssim(n, c["gt"])))

    # average crops per image, then mean +- std over images
    per_image = pd.DataFrame(rows).groupby(["pair_id", "condition", "method"], as_index=False)[["psnr", "ssim"]].mean()
    order = ["No denoising"] + CLASSICAL + list(DNCNN)
    for title, conds in [("Trial 1: Gaussian noise", [15, 25, 50]), ("Trial 2: real noise", ["real"])]:
        print(f"\n {title} (n={len(test_pairs)} images) ")
        for cond in conds:
            print(f"-- {'real noise' if cond == 'real' else f'sigma = {cond}'}")
            sub = per_image[per_image.condition == str(cond)]
            for m in order:
                v = sub[sub.method == m]
                print(f"  {m:18s} PSNR {v.psnr.mean():6.2f} ± {v.psnr.std():4.2f} dB   "
                      f"SSIM {v.ssim.mean():.3f} ± {v.ssim.std():.3f}")

    # trial 3: speed on one real-noise crop
    print(f"\n Trial 3: speed per {args.crop}x{args.crop} crop ")
    img = noisy["real"][0]
    for method in CLASSICAL:
        slow = method == "BM3D"  # ~3-5 s per call: time a single run
        ms = time_ms(lambda: run_classical(method, best[f"{method}|real"], img), 1 if slow else 50, warmup=not slow)
        print(f"  {method:18s} {ms:9.2f} ms  (CPU)")
    x = torch.from_numpy(img).permute(2, 0, 1)[None].to(device)
    with torch.no_grad():
        for name, model in models.items():
            ms = time_ms(lambda: model(x), 50, sync=device == "cuda")
            n_params = sum(p.numel() for p in model.parameters())
            print(f"  {name:18s} {ms:9.2f} ms  ({device.upper()}, {n_params:,} params)")

    print(f"\ndemo finished in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
