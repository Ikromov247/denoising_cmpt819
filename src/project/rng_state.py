import numpy as np

_rng = None

def init_rng(seed):
    global _rng
    if _rng is None:
        _rng = np.random.default_rng(seed)


def get_rng():
    if _rng is None:
        raise RuntimeError("Rng is not set")
    return _rng