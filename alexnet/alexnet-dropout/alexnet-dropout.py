import torch

def dropout(x: torch.Tensor, p: float, training: bool,
            mask: torch.Tensor) -> torch.Tensor:
    """
    Returns the inverted-dropout output with the shape and dtype of x.
    """
    return (x * mask)/(1 - p) if training else x
