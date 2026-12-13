
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class TorchRawFeatureBinaryModel(nn.Module):
    """
    Accepts raw EMBER feature vectors.

    Internally:
        raw features
          -> detector StandardScaler
          -> one-logit malware detector
          -> two-logit representation

    For one-logit output z, the equivalent two-class logits are [0, z].
    Softmax([0, z])[:, 1] equals sigmoid(z).
    """

    def __init__(
        self,
        model: nn.Module,
        sklearn_scaler,
    ):
        super().__init__()

        self.model = model
        self.model.eval()

        mean = np.asarray(sklearn_scaler.mean_, dtype=np.float32)
        scale = np.asarray(sklearn_scaler.scale_, dtype=np.float32)

        scale = np.where(scale == 0.0, 1.0, scale)

        self.register_buffer(
            "scaler_mean",
            torch.from_numpy(mean),
        )
        self.register_buffer(
            "scaler_scale",
            torch.from_numpy(scale),
        )

    def forward(self, raw_features: torch.Tensor) -> torch.Tensor:
        mean = self.scaler_mean.to(
            device=raw_features.device,
            dtype=raw_features.dtype,
        )
        scale = self.scaler_scale.to(
            device=raw_features.device,
            dtype=raw_features.dtype,
        )

        scaled_features = (raw_features - mean) / scale

        output = self.model(scaled_features)

        if isinstance(output, tuple):
            output = output[0]

        if output.ndim == 1:
            output = output.unsqueeze(1)

        if output.ndim != 2:
            raise ValueError(
                f"Unexpected model output shape: {tuple(output.shape)}"
            )

        if output.shape[1] == 1:
            benign_logit = torch.zeros_like(output)
            return torch.cat([benign_logit, output], dim=1)

        if output.shape[1] == 2:
            return output

        raise ValueError(
            "Binary detector must produce one logit or two class logits. "
            f"Received shape {tuple(output.shape)}."
        )
        
        
    
class NumpyCompatibleRawFeatureBinaryModel(nn.Module):
    """
    Accepts raw EMBER feature vectors.

    Internally:
        raw features
          -> detector StandardScaler
          -> one-logit malware detector
          -> two-logit representation

    For one-logit output z, the equivalent two-class logits are [0, z].
    Softmax([0, z])[:, 1] equals sigmoid(z).
    """

    def __init__(
        self,
        model: nn.Module,
        sklearn_scaler,
    ):
        super().__init__()

        self.model = model
        self.model.eval()

        mean = np.asarray(sklearn_scaler.mean_, dtype=np.float32)
        scale = np.asarray(sklearn_scaler.scale_, dtype=np.float32)

        scale = np.where(scale == 0.0, 1.0, scale)

        self.register_buffer(
            "scaler_mean",
            torch.from_numpy(mean),
        )
        self.register_buffer(
            "scaler_scale",
            torch.from_numpy(scale),
        )


    def forward(self, x):
        """
        Accept both Torch tensors and NumPy arrays.

        Torch input:
            returns a differentiable Torch tensor.

        NumPy input:
            returns a NumPy array, as required by MOEVA/Pymoo.
        """
        numpy_input = isinstance(x, np.ndarray)

        if numpy_input:
            x_numpy = np.asarray(
                x,
                dtype=np.float32,
            )

            # Pymoo may provide non-contiguous views.
            x_numpy = np.ascontiguousarray(
                x_numpy,
            )

            x_tensor = torch.from_numpy(
                x_numpy
            ).to(
                device=self.scaler_mean.device,
                dtype=self.scaler_mean.dtype,
            )

        elif torch.is_tensor(x):
            x_tensor = x.to(
                device=self.scaler_mean.device,
                dtype=self.scaler_mean.dtype,
            )

        else:
            x_tensor = torch.as_tensor(
                x,
                dtype=self.scaler_mean.dtype,
                device=self.scaler_mean.device,
            )

        mean = self.scaler_mean.to(
            device=x_tensor.device,
            dtype=x_tensor.dtype,
        )

        scale = self.scaler_scale.to(
            device=x_tensor.device,
            dtype=x_tensor.dtype,
        )

        # Prevent division by zero.
        safe_scale = torch.where(
            scale.abs() > 1e-12,
            scale,
            torch.ones_like(scale),
        )

        scaled_x = (
            x_tensor - mean
        ) / safe_scale

        logits = self.model(
            scaled_x
        )

        # Convert a one-logit binary detector into two-class logits:
        # class 0 = benign
        # class 1 = malware
        if logits.ndim == 1:
            malware_logit = logits

            logits = torch.stack(
                [
                    torch.zeros_like(malware_logit),
                    malware_logit,
                ],
                dim=1,
            )

        elif (
            logits.ndim == 2
            and logits.shape[1] == 1
        ):
            malware_logit = logits[:, 0]

            logits = torch.stack(
                [
                    torch.zeros_like(malware_logit),
                    malware_logit,
                ],
                dim=1,
            )

        elif (
            logits.ndim != 2
            or logits.shape[1] != 2
        ):
            raise ValueError(
                "Expected model output shaped (N,), (N, 1), or (N, 2), "
                f"received {tuple(logits.shape)}."
            )

        if numpy_input:
            return (
                logits
                .detach()
                .cpu()
                .numpy()
                .astype(
                    np.float32,
                    copy=False,
                )
            )

        return logits



class NumpyObjectiveModel:
    """
    Adapter used only by TabularBench ObjectiveCalculator.

    Input:
        NumPy array shaped (N, D)

    Output:
        NumPy array shaped (N, 2), containing the same two-class logits
        returned by RawFeatureBinaryModel.
    """

    def __init__(self, torch_model: torch.nn.Module):
        self.torch_model = torch_model

    def __call__(self, x):
        x_numpy = np.asarray(
            x,
            dtype=np.float32,
        )

        x_numpy = np.ascontiguousarray(
            x_numpy,
        )

        parameter = next(
            self.torch_model.parameters(),
            None,
        )

        if parameter is not None:
            device = parameter.device
            dtype = parameter.dtype
        else:
            device = self.torch_model.scaler_mean.device
            dtype = self.torch_model.scaler_mean.dtype

        x_tensor = torch.from_numpy(
            x_numpy
        ).to(
            device=device,
            dtype=dtype,
        )

        with torch.no_grad():
            output = self.torch_model(
                x_tensor
            )

        if output.ndim != 2 or output.shape[1] != 2:
            raise ValueError(
                "Objective model must return two-class logits shaped "
                f"(N, 2), received {tuple(output.shape)}."
            )

        return output.detach().cpu().numpy()
    
    
    

    
class CAAModelWrapper(torch.nn.Module):
    """
    Adapter for TabularBench ConstrainedAutoAttack.

    `wrapper_model` identifies the shared underlying model used by all
    component attacks, while forward() preserves the behavior of the existing
    raw-feature classifier adapter.
    """

    def __init__(self, base_model: torch.nn.Module):
        super().__init__()

        self.base_model = base_model

        # CAA checks:
        #     id(attack.model.wrapper_model)
        #
        # All CAA sub-attacks receive this same wrapper instance, so this
        # object provides a stable identity.
        self.wrapper_model = base_model

    def forward(self, x):
        return self.base_model(x)
    
    
class CAAObjectiveModel:
    """
    NumPy/Torch-compatible objective callable for MOEVA and
    ObjectiveCalculator.

    wrapper_model must be the exact model object used by CAPGD.
    """

    def __init__(self, shared_model):
        self.shared_model = shared_model

    @property
    def wrapper_model(self):
        return self.shared_model

    def __call__(self, x):
        return self.shared_model(x)
    
    
    
    


    