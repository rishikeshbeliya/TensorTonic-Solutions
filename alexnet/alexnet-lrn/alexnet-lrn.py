import torch
import torch.nn.functional as F

def local_response_normalization(x: torch.Tensor, k: float, n: int,
                                 alpha: float, beta: float) -> torch.Tensor:
    """
    Returns the channel-normalized tensor in NHWC layout with the shape and dtype of x.
    """
    r=n//2

    #x.shape ---> BHWC | C is outer therefore r on left and right will the job.
    padded = F.pad(x.pow(2), (r,r))
    # since C is outer unfolding in that dim i.e. -1
    x_term = (padded.unfold(dimension = - 1, step = 1, size = n)).sum(dim = - 1)
    #whole denominator i.e. scale
    scale = (k + (alpha/n)*x_term).pow(beta)

    return x/scale