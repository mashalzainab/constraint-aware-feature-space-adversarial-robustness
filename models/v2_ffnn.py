import torch 
import torch.nn as nn 
  

class PENetwork(nn.Module):
    def __init__(
        self,
        use_malware=True,
        use_counts=True,
        use_tags=True,
        n_tags=None,
        feature_dimension=1024,
        layer_sizes=None,
    ):
        super().__init__()

        self.use_malware = use_malware
        self.use_counts = use_counts
        self.use_tags = use_tags
        self.n_tags = n_tags

        if self.use_tags and self.n_tags is None:
            raise ValueError(
                "n_tags was None but tag prediction is enabled."
            )

        if layer_sizes is None:
            layer_sizes = [512, 512, 128]

        dropout = 0.05
        layers = []

        previous = feature_dimension

        for size in layer_sizes:
            layers.extend(
                [
                    nn.Linear(previous, size),
                    nn.LayerNorm(size),
                    nn.ELU(),
                    nn.Dropout(dropout),
                ]
            )
            previous = size

        self.model_base = nn.Sequential(*layers)

        self.malware_head = (
            nn.Sequential(nn.Linear(previous, 1))
            if use_malware
            else None
        )

        self.count_head = (
            nn.Linear(previous, 1)
            if use_counts
            else None
        )

        self.tag_head = (
            nn.Sequential(
                nn.Linear(previous, 64),
                nn.ELU(),
                nn.Linear(64, 64),
                nn.ELU(),
                nn.Linear(64, n_tags),
            )
            if use_tags
            else None
        )

    def forward(self, data):
        outputs = {}
        base_result = self.model_base(data)

        if self.malware_head is not None:
            outputs["malware"] = (
                self.malware_head(base_result).squeeze(-1)
            )

        if self.count_head is not None:
            outputs["count"] = (
                self.count_head(base_result).squeeze(-1)
            )

        if self.tag_head is not None:
            outputs["tags"] = self.tag_head(base_result)

        return outputs
    


