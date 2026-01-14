"""
Public (sanitized) stub of Exp_Long_Term_Forecast.

This file intentionally removes core training/validation/testing logic for
public GitHub release. It keeps the class/method signatures so that the
project can be imported and the repository structure remains intact.

Core code removed:
- data pipeline (data_provider, dataset slicing, trans_data handling)
- training loop (optimizer/loss/early stopping/learning rate schedule)
- validation and testing loops (decoder input construction, forward details)
- checkpoint loading with any absolute paths
"""

import warnings
from exp.exp_basic import Exp_Basic

warnings.filterwarnings("ignore")


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super().__init__(args)

    # ---- Helpers ----
    @staticmethod
    def _removed(feature_name: str):
        raise NotImplementedError(
            f"[Public Release] '{feature_name}' has been removed from this repository. "
            "Please contact the authors for the full implementation or use the provided "
            "documentation/pseudocode to re-implement it."
        )

    # ---- Required methods kept for compatibility ----
    def _build_model(self):
        # If you want the public repo to still instantiate a model skeleton,
        # you may implement a minimal placeholder model here.
        # For strict protection, we disable model construction.
        self._removed("_build_model (core model construction)")

    def _get_data(self, flag):
        # Data pipeline (including feature engineering & windowing) removed.
        self._removed("_get_data (data pipeline)")

    def _select_optimizer(self):
        # Optimization strategy removed.
        self._removed("_select_optimizer (optimizer selection)")

    def _select_criterion(self):
        # Loss selection removed.
        self._removed("_select_criterion (loss selection)")

    def vali(self, vali_data, vali_loader, criterion):
        # Validation loop removed (contains forward details & label shaping).
        self._removed("vali (validation loop)")

    def train(self, setting):
        # Training loop removed.
        self._removed("train (training loop)")

    def test(self, setting, test=0):
        # Testing / inference loop removed (also removed any checkpoint paths).
        self._removed("test (testing/inference loop)")
