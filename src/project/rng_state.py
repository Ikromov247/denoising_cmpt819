import numpy as np

_rng = None
_split_rng = None

def init_rng(seed):
    global _rng
    if _rng is None:
        _rng = np.random.default_rng(seed)

def init_split_rng(seed):
    global _split_rng
    if _split_rng is None:
        _split_rng = np.random.default_rng(seed)

def get_rng():
    if _rng is None:
        raise RuntimeError("Rng is not set")
    return _rng

def get_split_rng():
    if _split_rng is None:
        raise RuntimeError("Split rng is not set")
    return _split_rng