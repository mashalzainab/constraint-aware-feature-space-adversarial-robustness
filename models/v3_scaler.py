import numpy as np 
import torch 


class TorchSklearnStandardScaler:
    """
    Torch-compatible wrapper around a fitted sklearn StandardScaler.

    Mirrors raw_to_scaled_torch / scaled_to_raw_torch from
    train_ember_v3_constraint_aware_pgd.py, so PPGD operates in the
    SAME space that per_feature_epsilon_scaled and the global L2
    budget were calibrated against.
    """

    def __init__(self, sklearn_scaler, eps: float = 1e-12):
        mean = np.asarray(sklearn_scaler.mean_, dtype=np.float32)
        scale = np.asarray(sklearn_scaler.scale_, dtype=np.float32)
        scale = np.where(np.abs(scale) < eps, 1.0, scale)

        self.mean = torch.from_numpy(mean).view(1, -1)
        self.scale = torch.from_numpy(scale).view(1, -1)

    def _tensors_for(self, x: torch.Tensor):
        mean = self.mean.to(device=x.device, dtype=x.dtype)
        scale = self.scale.to(device=x.device, dtype=x.dtype)
        return mean, scale

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        mean, scale = self._tensors_for(x)
        return (x - mean) / scale

    def inverse_transform(self, x: torch.Tensor) -> torch.Tensor:
        mean, scale = self._tensors_for(x)
        return x * scale + mean
    
    
    
    

class TorchBoundedMinMaxScaler:
    """
    Maps raw feature values from [lower_bounds, upper_bounds] to [0, 1].

    This scaler is used only by the attack. It is not the StandardScaler
    used to train the malware detector.
    """

    def __init__(
        self,
        lower_bounds,
        upper_bounds,
        eps: float = 1e-12,
    ):
        lower = torch.as_tensor(lower_bounds, dtype=torch.float32)
        upper = torch.as_tensor(upper_bounds, dtype=torch.float32)

        if lower.ndim != 1 or upper.ndim != 1:
            raise ValueError("Bounds must be one-dimensional.")

        if lower.shape != upper.shape:
            raise ValueError(
                f"Bounds have different shapes: {lower.shape} and {upper.shape}"
            )

        if torch.any(upper < lower):
            bad = torch.where(upper < lower)[0]
            raise ValueError(
                f"Upper bound is below lower bound for features: "
                f"{bad[:20].tolist()}"
            )

        self.lower_bounds = lower
        self.upper_bounds = upper
        self.eps = float(eps)

    def _bounds_for(self, x: torch.Tensor):
        lower = self.lower_bounds.to(device=x.device, dtype=x.dtype)
        upper = self.upper_bounds.to(device=x.device, dtype=x.dtype)
        return lower, upper

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        lower, upper = self._bounds_for(x)
        scale = upper - lower

        safe_scale = torch.where(
            scale.abs() > self.eps,
            scale,
            torch.ones_like(scale),
        )

        transformed = (x - lower) / safe_scale

        # Constant features are represented as zero in attack space.
        transformed = torch.where(
            scale.abs() > self.eps,
            transformed,
            torch.zeros_like(transformed),
        )

        return transformed

    def inverse_transform(self, x: torch.Tensor) -> torch.Tensor:
        lower, upper = self._bounds_for(x)
        scale = upper - lower
        return lower + x * scale

    def transform_mask(self, mask: torch.Tensor) -> torch.Tensor:
        """
        No dimensional expansion is performed, so the mask is unchanged.
        """
        return mask.to(dtype=torch.float32)
    



    
class NumpyCompatibleBoundedMinMaxScaler:
    def __init__(
        self,
        lower_bounds,
        upper_bounds,
    ):
        self.lower_bounds = torch.as_tensor(
            lower_bounds,
            dtype=torch.float32,
        ).detach().clone()

        self.upper_bounds = torch.as_tensor(
            upper_bounds,
            dtype=torch.float32,
        ).detach().clone()

        if self.lower_bounds.shape != self.upper_bounds.shape:
            raise ValueError(
                "lower_bounds and upper_bounds must have identical shapes."
            )

    def _bounds_for(self, x):
        """
        Return bounds matching the input backend.

        Torch input -> Torch bounds
        NumPy input -> NumPy bounds
        """
        if torch.is_tensor(x):
            lower = self.lower_bounds.to(
                device=x.device,
                dtype=x.dtype,
            )

            upper = self.upper_bounds.to(
                device=x.device,
                dtype=x.dtype,
            )

            return lower, upper

        x_numpy = np.asarray(x)

        if np.issubdtype(
            x_numpy.dtype,
            np.floating,
        ):
            output_dtype = x_numpy.dtype
        else:
            output_dtype = np.float32

        lower = (
            self.lower_bounds
            .detach()
            .cpu()
            .numpy()
            .astype(
                output_dtype,
                copy=False,
            )
        )

        upper = (
            self.upper_bounds
            .detach()
            .cpu()
            .numpy()
            .astype(
                output_dtype,
                copy=False,
            )
        )

        return lower, upper

    def transform(self, x):
        """
        Raw feature space -> normalized [0, 1] feature space.

        Supports both torch.Tensor and np.ndarray.
        """
        lower, upper = self._bounds_for(x)

        if torch.is_tensor(x):
            span = upper - lower

            safe_span = torch.where(
                span.abs() > 1e-12,
                span,
                torch.ones_like(span),
            )

            transformed = (
                x - lower
            ) / safe_span

            # Constant-range features map to zero.
            transformed = torch.where(
                span.abs() > 1e-12,
                transformed,
                torch.zeros_like(transformed),
            )

            return torch.clamp(
                transformed,
                0.0,
                1.0,
            )

        x_numpy = np.asarray(
            x,
            dtype=np.float32,
        )

        span = upper - lower

        valid_span = (
            np.abs(span) > 1e-12
        )

        safe_span = np.where(
            valid_span,
            span,
            1.0,
        )

        transformed = (
            x_numpy - lower
        ) / safe_span

        transformed = np.where(
            valid_span,
            transformed,
            0.0,
        )

        return np.clip(
            transformed,
            0.0,
            1.0,
        ).astype(
            np.float32,
            copy=False,
        )

    def inverse_transform(self, x):
        """
        Normalized feature space -> raw feature space.

        Supports both torch.Tensor and np.ndarray.
        """
        lower, upper = self._bounds_for(x)

        if torch.is_tensor(x):
            span = upper - lower

            return (
                x * span
                + lower
            )

        x_numpy = np.asarray(
            x,
            dtype=np.float32,
        )

        span = upper - lower

        return (
            x_numpy * span
            + lower
        ).astype(
            np.float32,
            copy=False,
        )

    def transform_mask(self, mask):
        """
        This scaler does not reorder or expand features,
        so the feature mask is unchanged.
        """
        return mask
    
    