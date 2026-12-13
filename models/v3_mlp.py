import torch 
import torch.nn as nn 
 

# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------

class EmberNNTorch(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 4000),
            nn.ReLU(),
            nn.BatchNorm1d(4000),
            nn.Dropout(0.5),

            nn.Linear(4000, 2000),
            nn.ReLU(),
            nn.BatchNorm1d(2000),
            nn.Dropout(0.5),

            nn.Linear(2000, 100),
            nn.ReLU(),
            nn.BatchNorm1d(100),
            nn.Dropout(0.5),

            nn.Linear(100, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)

