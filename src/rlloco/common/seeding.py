"""Gestion centralisée des seeds"""
import random

import numpy as np
import torch

# Je ne fais ici que les seed globaux
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

