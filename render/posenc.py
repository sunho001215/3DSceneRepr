import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    """
    Classic NeRF positional encoding for coordinates or view directions.
    """
    def __init__(
        self,
        num_freqs: int = 10,
        include_input: bool = True,
        log_space: bool = True,
    ):
        super().__init__()
        self.num_freqs = num_freqs
        self.include_input = include_input

        if log_space:
            self.freq_bands = 2.0 ** torch.linspace(0.0, num_freqs - 1, num_freqs)
        else:
            self.freq_bands = torch.linspace(2.0 ** 0.0, 2.0 ** (num_freqs - 1), num_freqs)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply positional encoding to the input tensor x.
        """
        out = [x] if self.include_input else []
        for freq in self.freq_bands.to(x.device):
            out.append(torch.sin(x * freq))
            out.append(torch.cos(x * freq))
        return torch.cat(out, dim=-1)