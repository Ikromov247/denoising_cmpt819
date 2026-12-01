import argparse
import itertools
import json
import os
import time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import skimage.io as skio
import torch
from scipy.stats import wilcoxon
from skimage.metrics import structural_similarity

from src.project import classic_methods, deepcnn

RECORDS_PATH = "training_valid_records.jsonl"
SEPARATED_DIR = Path("/u2/users/piz693/SIDD-small/SRGB/train/separated")
CONDITIONS = ["real", 15, 25, 50]
CLASSICAL = ["Mean", "Bilateral", "BM3D"]
DNCNN = {"DnCNN (synthetic)": "synthrun", "DnCNN (real)": "realrun"}

TUNING_GRIDS = {
    "Mean": [dict(k=k) for k in (3, 5, 7, 9, 11)],
    "Bilateral": [dict(d=d, sigma_color=sc, sigma_space=ss)
                  for d, sc, ss in itertools.product((5, 9, 13), (10, 25, 50, 75, 100, 150), (3, 5, 10))],
    "BM3D": [dict(sigma=s) for s in (2, 4, 6, 8, 10, 15, 20, 30, 40, 50)],  # only used for real noise
}


# ---------------------------------------------------------------- data

def load_record(run_id):
    with open(RECORDS_PATH, encoding="utf-8") as f:
        for line in f:
            if line.strip() and json.loads(line)["id"] == run_id:
                return json.loads(line)
    raise KeyError(f"run {run_id} not found in {RECORDS_PATH}")


def to_scenes(ids):
    """records store either scene ids ('001') or full pair ids (older runs) -> set of scene ids"""
    return {i.split("_")[1] if "_" in i else i for i in ids}


def pairs_in_scenes(scenes):
    return sorted(p.name for p in SEPARATED_DIR.iterdir() if p.name.split("_")[1] in scenes)


def sample_crops(pair_ids, crops_per_image, size, seed):
    """random crops from full-resolution pairs -> list of dicts with gt / real noisy as float32 in [0, 1]"""
    rng = np.random.default_rng(seed)
    crops = []
    for pair_id in pair_ids:
        gt = skio.imread(SEPARATED_DIR / pair_id / "clean.png")
        noisy = skio.imread(SEPARATED_DIR / pair_id / "noisy.png")
        h, w = gt.shape[:2]
        for c in range(crops_per_image):
            y, x = int(rng.integers(0, h - size + 1)), int(rng.integers(0, w - size + 1))
            crops.append(dict(
                pair_id=pair_id, crop=c, y=y, x=x,
                gt=gt[y:y + size, x:x + size].astype(np.float32) / 255.0,
                real=noisy[y:y + size, x:x + size].astype(np.float32) / 255.0,
            ))
    return crops


def noisy_version(crop, condition, rng):
    if condition == "real":
        return crop["real"]
    return np.clip(crop["gt"] + rng.standard_normal(crop["gt"].shape, dtype=np.float32) * condition / 255.0, 0, 1)


def make_noisy(crops, seed):
    """{condition: [noisy crop, ...]} with a fixed noise stream per condition"""
    out = {}
    for ci, cond in enumerate(CONDITIONS):
        rng = np.random.default_rng([seed, ci])
        out[cond] = [noisy_version(c, cond, rng) for c in crops]
    return out


# ---------------------------------------------------------------- methods

def run_classical(method, params, noisy):
    """noisy: float [0,1] -> float [0,1]. Mean/bilateral work in [0,255] units so sigma_color matches pixel values."""
    if method == "BM3D":
        return classic_methods.bm3d_filtering(noisy, params["sigma"])
    x = noisy * 255.0
    if method == "Mean":
        out = classic_methods.mean_filtering(x, params["k"])
    elif method == "Bilateral":
        out = classic_methods.bilateral_filterting(x, params["d"], params["sigma_color"], params["sigma_space"])
    else:
        raise NameError(method)
    return np.clip(out / 255.0, 0, 1).astype(np.float32)


def psnr(pred, gt):
    return float(10 * np.log10(1.0 / np.mean((pred - gt) ** 2)))


def ssim(pred, gt):
    return float(structural_similarity(pred, gt, channel_axis=2, data_range=1.0))


def _classical_task(args):
    """worker: denoise one crop and score it"""
    method, params, noisy, gt = args
    pred = run_classical(method, params, noisy)
    return psnr(pred, gt), ssim(pred, gt)


def _classical_psnr_task(args):
    method, params, noisy, gt = args
    return psnr(run_classical(method, params, noisy), gt)


def load_dncnn(record, device):
    model = deepcnn.DnCNN(record["depth"])
    ckpt = torch.load(Path(record["run_dir"]) / "best_checkpoint.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()


@torch.no_grad()
def run_dncnn(model, noisy_list, device, batch=16):
    preds = []
    for i in range(0, len(noisy_list), batch):
        x = torch.from_numpy(np.stack(noisy_list[i:i + batch])).permute(0, 3, 1, 2).to(device)
        preds.extend(model(x).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy())
    return preds


# ---------------------------------------------------------------- tuning

def tune_classical(val_crops, val_noisy, pool):
    """best params per (method, condition) by mean val PSNR"""
    best = {}
    for cond in CONDITIONS:
        for method in CLASSICAL:
            if method == "BM3D" and cond != "real":
                best[f"{method}|{cond}"] = dict(sigma=cond)  # true sigma
                continue
            grid = TUNING_GRIDS[method]
            tasks = [(method, p, n, c["gt"]) for p in grid for n, c in zip(val_noisy[cond], val_crops)]
            scores = np.array(pool.map(_classical_psnr_task, tasks, chunksize=8)).reshape(len(grid), -1).mean(1)
            i = int(np.argmax(scores))
            best[f"{method}|{cond}"] = grid[i]
            print(f"  [tune] {method:9s} | {str(cond):4s} | {grid[i]} -> val PSNR {scores[i]:.2f}")
    return best


# ---------------------------------------------------------------- statistics

def holm(pvals):
    """Holm-Bonferroni adjusted p-values"""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def pairwise_wilcoxon(per_image, methods, conditions):
    rows = []
    for cond in conditions:
        for metric in ("psnr", "ssim"):
            table = per_image[per_image.condition == str(cond)].pivot(index="pair_id", columns="method", values=metric)
            block = []
            for a, b in itertools.combinations(methods, 2):
                d = table[a] - table[b]
                try:
                    p = wilcoxon(table[a], table[b]).pvalue
                except ValueError:  # all differences zero
                    p = 1.0
                block.append(dict(condition=str(cond), metric=metric, method_a=a, method_b=b, n=len(d),
                                  mean_a=table[a].mean(), mean_b=table[b].mean(),
                                  median_diff=d.median(), a_better_frac=(d > 0).mean(), p=p))
            for row, padj in zip(block, holm([r["p"] for r in block])):
                row["p_holm"] = padj
                row["significant"] = padj < 0.05
            rows.extend(block)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser("Evaluate all methods for trials 1, 2 and 4")
    parser.add_argument("--synthrun", type=str, required=True, help="run id of the DnCNN trained on synthetic noise")
    parser.add_argument("--realrun", type=str, required=True, help="run id of the DnCNN trained on real noise")
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--cropsperimage", type=int, default=4)
    parser.add_argument("--valcropsperimage", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0, help="crop positions and synthetic noise")
    parser.add_argument("--workers", type=int, default=8, help="processes for the classical methods")
    parser.add_argument("--quick", action="store_true", help="smoke test: 4 test images, 1 crop each")
    args = parser.parse_args()

    out_dir = Path("results") / f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- splits from the training records
    records = {name: load_record(getattr(args, key)) for name, key in DNCNN.items()}
    test_scenes = {n: to_scenes(r["test_pairs"]) for n, r in records.items()}
    val_scenes = {n: to_scenes(r["val_pairs"]) for n, r in records.items()}
    assert len({frozenset(s) for s in test_scenes.values()}) == 1, f"models have different test scenes: {test_scenes}"
    test_scenes, val_scenes = next(iter(test_scenes.values())), next(iter(val_scenes.values()))
    test_pairs, val_pairs = pairs_in_scenes(test_scenes), pairs_in_scenes(val_scenes)
    if args.quick:
        test_pairs, val_pairs = test_pairs[:4], val_pairs[:4]
        args.cropsperimage = args.valcropsperimage = 1
    print(f"test scenes {sorted(test_scenes)}: {len(test_pairs)} images | val scenes {sorted(val_scenes)}: {len(val_pairs)} images")

    # --- crops + noise (val and test use different seeds)
    t0 = time.time()
    val_crops = sample_crops(val_pairs, args.valcropsperimage, args.crop, seed=args.seed + 1000)
    test_crops = sample_crops(test_pairs, args.cropsperimage, args.crop, seed=args.seed)
    val_noisy, test_noisy = make_noisy(val_crops, args.seed + 1000), make_noisy(test_crops, args.seed)
    print(f"loaded {len(val_crops)} val / {len(test_crops)} test crops in {time.time() - t0:.0f}s")

    rows = []
    with Pool(args.workers) as pool:
        # --- tune classical methods on val
        print("tuning classical methods on validation crops...")
        t0 = time.time()
        best = tune_classical(val_crops, val_noisy, pool)
        (out_dir / "tuned_params.json").write_text(json.dumps(best, indent=2))
        print(f"tuning took {time.time() - t0:.0f}s")

        # --- classical methods on test
        for cond in CONDITIONS:
            for method in CLASSICAL:
                t0 = time.time()
                params = best[f"{method}|{cond}"]
                tasks = [(method, params, n, c["gt"]) for n, c in zip(test_noisy[cond], test_crops)]
                for c, (p, s) in zip(test_crops, pool.map(_classical_task, tasks, chunksize=4)):
                    rows.append(dict(pair_id=c["pair_id"], crop=c["crop"], condition=str(cond), method=method, psnr=p, ssim=s))
                print(f"  {method:18s} | {str(cond):4s} | {time.time() - t0:.0f}s")

    # --- DnCNNs on test
    for name, record in records.items():
        model = load_dncnn(record, device)
        for cond in CONDITIONS:
            preds = run_dncnn(model, test_noisy[cond], device)
            for c, pred in zip(test_crops, preds):
                rows.append(dict(pair_id=c["pair_id"], crop=c["crop"], condition=str(cond), method=name,
                                 psnr=psnr(pred, c["gt"]), ssim=ssim(pred, c["gt"])))
        print(f"  {name} (depth {record['depth']}) done")

    # noisy input as a reference row
    for cond in CONDITIONS:
        for c, n in zip(test_crops, test_noisy[cond]):
            rows.append(dict(pair_id=c["pair_id"], crop=c["crop"], condition=str(cond), method="Noisy input",
                             psnr=psnr(n, c["gt"]), ssim=ssim(n, c["gt"])))

    # --- tables
    per_crop = pd.DataFrame(rows)
    per_image = per_crop.groupby(["pair_id", "condition", "method"], as_index=False)[["psnr", "ssim"]].mean()
    summary = (per_image.groupby(["condition", "method"])
               .agg(psnr_mean=("psnr", "mean"), psnr_std=("psnr", "std"),
                    ssim_mean=("ssim", "mean"), ssim_std=("ssim", "std"), n_images=("psnr", "size"))
               .reset_index())
    methods = CLASSICAL + list(DNCNN)
    stats = pairwise_wilcoxon(per_image, methods, CONDITIONS)

    per_crop.to_csv(out_dir / "per_crop.csv", index=False)
    per_image.to_csv(out_dir / "per_image.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    stats.to_csv(out_dir / "wilcoxon.csv", index=False)
    (out_dir / "config.json").write_text(json.dumps(
        dict(vars(args), test_scenes=sorted(test_scenes), val_scenes=sorted(val_scenes),
             n_test_images=len(test_pairs), n_val_images=len(val_pairs)), indent=2))

    # --- print trial views
    pd.set_option("display.width", 200)
    fmt = lambda df: df.round(3).to_string(index=False)
    order = ["Noisy input"] + methods
    view = lambda conds: (summary[summary.condition.isin([str(c) for c in conds])]
                          .assign(method=lambda d: pd.Categorical(d.method, order)).sort_values(["condition", "method"]))

    print("\n=== Trial 1: Gaussian noise, all methods ===")
    print(fmt(view([15, 25, 50])))
    print("\n=== Trial 2: real noise, all methods ===")
    print(fmt(view(["real"])))
    print("\n=== Trial 4: DnCNN real vs synthetic training ===")
    t4 = view(CONDITIONS)
    print(fmt(t4[t4.method.isin(list(DNCNN))]))
    print(fmt(stats[(stats.method_a == "DnCNN (synthetic)") & (stats.method_b == "DnCNN (real)")]
              [["condition", "metric", "mean_a", "mean_b", "median_diff", "p", "p_holm", "significant"]]))
    print(f"\nsaved results to {out_dir}")


if __name__ == "__main__":
    main()
