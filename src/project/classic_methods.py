import numpy as np
import cv2
import bm3d


def mean_filtering(img:np.ndarray, sigma:int):
    """
    Perform mean filtering on img using sigma * sigma shape filter 
    Args:
        img: Input image to be blurred
        sigma: Filter size
    Returns:
        Denoised image
    """
    return cv2.blur(img, (sigma, sigma))

def bilateral_filterting(img:np.ndarray, dist, sigma_color:int, sigma_space:int):
    """
    Perform bilateral filtering on img. For sigma_color, a good value to start is noise sigma or higher. 
    Args:
        img: Input image to be blurred
        dist: Diameter of pixel area to be used in filtering. Overrides sigma_space in opencv
        sigma_color: Weight to color intensity difference. Larger=more different colors considered 
        sigma_space: Size of domain used in filtering. Larger=wider neighborhood used.
    Returns:
        Denosied image
    """
    return cv2.bilateralFilter(
        img, 
        d=dist,
        sigmaColor=sigma_color,
        sigmaSpace=sigma_space
    )


def bm3d_filtering(img:np.ndarray, sigma:float):
    """
    Perform BM3D (block-matching and 3D filtering) on a colour image, using the `bm3d` library.
    Similar patches are grouped into 3D stacks, filtered jointly in a transform domain, and aggregated back.
    Args:
        img: Input RGB image, float in [0, 1]
        sigma: Assumed noise standard deviation, in [0, 255] intensity units
    Returns:
        Denoised image, float32 in [0, 1]
    """
    out = bm3d.bm3d_rgb(img.astype(np.float32), sigma_psd=sigma / 255.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)
