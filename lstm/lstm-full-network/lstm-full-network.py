import torch

def lstm_forward(X: torch.Tensor, W_f: torch.Tensor, W_i: torch.Tensor,
                 W_c: torch.Tensor, W_o: torch.Tensor, b_f: torch.Tensor,
                 b_i: torch.Tensor, b_c: torch.Tensor, b_o: torch.Tensor,
                 W_y: torch.Tensor, b_y: torch.Tensor) -> dict:
    """
    Returns a dictionary with outputs of shape (N, T, O), final_hidden_state of shape (N, H) and final_cell_state of shape (N, H), all with the dtype of X.
    """
    batch, steps, _ = X.shape
    hidden = torch.zeros(batch, b_f.shape[0], dtype = X.dtype)
    c_t = torch.zeros_like(hidden)
    outputs = list()
    
    for step in range(steps):
        features = torch.cat([hidden, X[:, step ,:]], dim = -1)
        #1. Forget Gate
        f_t = torch.sigmoid(features @ W_f.T + b_f)
    
        #2. Input Gate
        i_t = torch.sigmoid(features @ W_i.T + b_i)
    
        #3. Candidate State (C tilde)
        c_tilde = torch.tanh(features @ W_c.T + b_c)
    
        #4. Updated Cell State
        c_t = f_t*c_t + i_t*c_tilde
    
        #5. Output Gate
        o_t = torch.sigmoid(features@W_o.T + b_o)
    
        #6. Hiiden State
        hidden = o_t * torch.tanh(c_t)

        #7. Output
        outputs.append(hidden@W_y.T + b_y)

    return {
        "outputs": torch.stack(outputs, dim= 1),
        "final_hidden_state": hidden,
        "final_cell_state": c_t
    }