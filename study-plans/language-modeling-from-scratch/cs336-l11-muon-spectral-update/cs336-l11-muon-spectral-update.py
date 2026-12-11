import torch

def muon_spectral_update(
    parameter: torch.Tensor, 
    gradient: torch.Tensor,
    previous_momentum: torch.Tensor, 
    momentum_coefficient: int | float,
    learning_rate: int | float,
    ) -> dict:
    """
    Returns a dict of tensors: new_parameter, new_momentum, orthogonalized_update.
    """
    dic_tensor = dict()
    
    bt = momentum_coefficient * previous_momentum + gradient
    u,_,v_t = torch.linalg.svd(bt.float(), full_matrices = False)
    o_t = (u@v_t).to(parameter.dtype)
    w_t1 = parameter - learning_rate*o_t
    dic_tensor['new_parameter'] = w_t1
    dic_tensor['new_momentum'] = bt
    dic_tensor['orthogonalized_update'] = o_t

    return dic_tensor