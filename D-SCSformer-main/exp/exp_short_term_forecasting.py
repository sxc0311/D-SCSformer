"""
Public (sanitized) stub of Exp_Short_Term_Forecast.

This file intentionally removes core training/validation/testing logic for
public GitHub release. It keeps the class/method signatures so that the
project can be imported and the repository structure remains intact.

Core code removed:
- data pipeline (data_provider, M4 dataset utilities)
- model training loop & loss functions
- validation/testing loops (decoder input construction, forward details)
- M4 evaluation & result export
"""

import warnings
from exp.exp_basic import Exp_Basic

warnings.filterwarnings("ignore")


class Exp_Short_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super().__init__(args)

    # ---- Helpers ----
    @staticmethod
    def _removed(feature_name: str):
        raise NotImplementedError(
            f"[Public Release] '{feature_name}' has been removed from this repository. "
            "Please contact the authors for the full implementation or re-implement it "
            "based on the paper/README."
        )

    # ---- Required methods kept for compatibility ----
    def _build_model(self):
        # In the original code, M4-specific horizon/seq_len/label_len were set here,
        # and a model instance was built from self.model_dict.
        self._removed("_build_model (M4 config + core model construction)")

    def _get_data(self, flag):
        # Data pipeline removed (includes M4 loader and window extraction).
        self._removed("_get_data (data pipeline)")

    def _select_optimizer(self):
        self._removed("_select_optimizer (optimizer selection)")

    def _select_criterion(self, loss_name="MSE"):
        # Original supported: MSE / MAPE / MASE / SMAPE
        self._removed("_select_criterion (loss/metric selection)")

    def train(self, setting):
        # Training loop removed.
        self._removed("train (training loop)")

    def vali(self, train_loader, vali_loader, criterion):
        # Validation loop removed (contains window extraction + forward details).
        self._removed("vali (validation loop)")

    def test(self, setting, test=0):
        # Testing / export / M4 evaluation removed.
        self._removed("test (testing/inference + export)")
