
import torch 
import torch.nn as nn
from models.v2_scaler import TorchSignedLogScaler 

# =========================================================
# Raw-feature wrapper for PPGD
# =========================================================

class SorelRawFeatureBinaryModel(
    nn.Module
):
    """
    Adapter used by PPGD.

    Input:
        raw 2381-dimensional EMBER-v2 features

    Processing:
        raw
          -> signed-log
          -> PENetwork
          -> malware logit

    Output:
        two logits:

            [0, malware_logit]

    This preserves the interface expected by the existing PPGD code.
    """

    def __init__(
        self,
        model: nn.Module,
        scaler: TorchSignedLogScaler,
    ) -> None:

        super().__init__()

        self.model = model
        self.scaler = scaler

    def forward(
        self,
        raw_features: torch.Tensor,
    ) -> torch.Tensor:

        scaled_features = (
            self.scaler.transform(
                raw_features
            )
        )

        outputs = self.model(
            scaled_features
        )

        if not isinstance(
            outputs,
            dict,
        ):
            raise TypeError(
                "SOREL PENetwork must return "
                "a dictionary."
            )

        if "malware" not in outputs:
            raise KeyError(
                "SOREL PENetwork output does not "
                "contain the 'malware' head."
            )

        malware_logit = (
            outputs[
                "malware"
            ]
            .reshape(-1)
        )

        benign_logit = torch.zeros_like(
            malware_logit
        )

        return torch.stack(
            [
                benign_logit,
                malware_logit,
            ],
            dim=1,
        )


