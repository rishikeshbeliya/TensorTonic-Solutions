import torch

def input_gate(h_prev: torch.Tensor, x_t: torch.Tensor,
               W_i: torch.Tensor, b_i: torch.Tensor,
               W_c: torch.Tensor, b_c: torch.Tensor) -> dict:
    """
    Returns a dictionary with input_gate and candidate_state, each with the shape and dtype of h_prev.
    """
    features = torch.cat([h_prev, x_t], dim = - 1)
    return {
        "input_gate": torch.sigmoid(features @ W_i.T + b_i), 
        "candidate_state": torch.tanh(features @ W_c.T + b_c)
    }