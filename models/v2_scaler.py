import torch 

class TorchSignedLogScaler:
    """
    Exact SOREL/EMBER-v2 feature transformation.

    forward:
        sign(x) * log1p(abs(x))

    inverse:
        sign(z) * expm1(abs(z))
    """

    def transform(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        return (
            torch.sign(x)
            * torch.log1p(
                torch.abs(x)
            )
        )

    def inverse_transform(
        self,
        z: torch.Tensor,
    ) -> torch.Tensor:

        return (
            torch.sign(z)
            * torch.expm1(
                torch.abs(z)
            )
        )
        
        
        
        
