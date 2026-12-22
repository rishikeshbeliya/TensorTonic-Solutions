import torch
import torch.nn.functional as F

def local_response_normalization(x: torch.Tensor, k: float, n: int,
                                 alpha: float, beta: float) -> torch.Tensor:
    """
    Returns the channel-normalized tensor in NHWC layout with the shape and dtype of x.
    """
    #X: BHWC
    r = n//2
    padded = F.pad(x.pow(2), (r,r))
    window = (padded.unfold(dimension = - 1, size = n, step = 1)).sum(dim=-1)
    scale = (k + window * (alpha/n)).pow(beta)
    return x/scale
    # return ((F.local_response_norm(
    #     x.permute(0,3,1,2),
    #     size = n,
    #     alpha = alpha,
    #     beta = beta, 
    #     k = k
    # )).permute(0,2,3,1)).to(dtype = x.dtype)
