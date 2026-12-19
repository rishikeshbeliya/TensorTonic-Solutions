import torch

def lstm_cell(x_t: torch.Tensor, h_prev: torch.Tensor, C_prev: torch.Tensor,
              W_f: torch.Tensor, W_i: torch.Tensor, W_c: torch.Tensor, W_o: torch.Tensor,
              b_f: torch.Tensor, b_i: torch.Tensor, b_c: torch.Tensor, b_o: torch.Tensor) -> dict:
    """
    Returns a dictionary with hidden_state and cell_state, both with the shape of h_prev and the dtype of x_t.
    """
    features = torch.cat([h_prev, x_t], dim = - 1)

    #1. Forget Gate
    f_t = torch.sigmoid(features @ W_f.T + b_f)

    #2. Input Gate
    i_t = torch.sigmoid(features @ W_i.T + b_i)

    #3. Candidate State (C tilde)
    c_tilde = torch.tanh(features @ W_c.T + b_c)

    #4. Updated Cell State
    c_t = f_t*C_prev + i_t*c_tilde

    #5. Output Gate
    o_t = torch.sigmoid(features@W_o.T + b_o)

    #6. Hiiden State
    h_t = o_t * torch.tanh(c_t)

    return {
        "hidden_state" : h_t,
        "cell_state": c_t
    }
