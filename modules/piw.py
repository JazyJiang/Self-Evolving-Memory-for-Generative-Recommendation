import json
import os
from typing import Dict

import numpy as np


class PersonalizedImitationWeights:
    """
    Lightweight PIW utility:
    - supports loading/saving user->weight mapping
    - provides safe default when user is unseen
    """

    def __init__(self, clip_min: float = 0.05, clip_max: float = 0.95):
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.weights: Dict[int, float] = {}

    def get(self, user_ids):
        vals = []
        for uid in user_ids:
            uid = int(uid)
            vals.append(self.weights.get(uid, 0.5))
        arr = np.asarray(vals, dtype=np.float32)
        arr = np.clip(arr, self.clip_min, self.clip_max)
        return arr

    def fit_from_drift(self, drift_dict: Dict[int, float]):
        if not drift_dict:
            self.weights = {}
            return
        drifts = np.asarray(list(drift_dict.values()), dtype=np.float32)
        dmin, dmax = float(drifts.min()), float(drifts.max())
        gap = max(dmax - dmin, 1e-8)
        self.weights = {}
        for uid, d in drift_dict.items():
            # w is the plasticity weight: higher drift → higher w → higher plasticity
            # In SAIL:  (1.0 - w_mean) * stab_loss → stable users (low drift, low w) get high stability
            # In PISA:  w_mean * plastic_loss → plastic users (high drift, high w) get high plasticity
            #           (1.0 - w_mean) * stab_loss → stable users (low drift, low w) get high stability
            w = (float(d) - dmin) / gap
            w = max(self.clip_min, min(self.clip_max, w))
            self.weights[int(uid)] = float(w)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({str(k): v for k, v in self.weights.items()}, f, ensure_ascii=True, indent=2)

    def load(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.weights = {int(k): float(v) for k, v in raw.items()}
