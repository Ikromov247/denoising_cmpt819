import torch
from skimage.metrics import structural_similarity as ssim

def batch_psnr(pred:torch.Tensor, gt:torch.Tensor, max_val=1.0):
    pred = pred.clamp(0.0, max_val)
    mse = ((pred - gt) ** 2).flatten(1).mean(dim=1)
    return 10 * torch.log10(
        (max_val**2) / mse
    )
