import torch

def bptt_single_step(dh_next: torch.Tensor, h_t: torch.Tensor,
                     h_prev: torch.Tensor, x_t: torch.Tensor,
                     W_hh: torch.Tensor, W_xh: torch.Tensor) -> dict:
    """
    Returns a dictionary with dh_prev, dx, dW_hh, dW_xh and db_h, all with the dtype of dh_next.
    """
    dW_hh = torch.zeros_like(W_hh)
    dW_xh = torch.zeros_like(W_xh)
    db_h = torch.zeros(W_hh.shape[0], dtype = dh_next.dtype)

    dh_prev_rows = []
    dx_rows = []

    for n in range(dh_next.shape[0]):
        da = dh_next[n] * (1 - h_t[n] ** 2)
        dh_prev_rows.append(da @ W_hh)
        dx_rows.append(da @ W_xh)
        dW_hh += torch.outer(da, h_prev[n])
        dW_xh += torch.outer(da, x_t[n])
        db_h += da
    return {
        "dh_prev": torch.stack(dh_prev_rows),
        "dx": torch.stack(dx_rows),
        "dW_hh": dW_hh,
        "dW_xh": dW_xh,
        "db_h": db_h,
    }