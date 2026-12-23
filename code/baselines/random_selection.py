import numpy as np


def random_n(size):
    return np.random.Generator(np.random.PCG64(42)).integers(1, 6, size=size)
