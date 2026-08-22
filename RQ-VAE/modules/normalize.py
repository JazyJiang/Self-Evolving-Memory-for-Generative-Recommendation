import torch
from torch import nn
from torch import Tensor
from torch.nn import functional as F

def l2norm(x: Tensor, dim: int = -1, eps: float = 1e-12) -> Tensor:
    """
    L2 normalization.
    """
    return F.normalize(x, p=2, dim=dim, eps=eps)

class L2Norm(nn.Module):
    """
    L2 normalization layer.
    """
    def __init__(
        self,
        dim: int = -1,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.
        """
        return l2norm(x, dim=self.dim, eps=self.eps)
