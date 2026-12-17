import torch

class GRU:
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        self.hidden_dim = hidden_dim
        scale = (2.0 / (input_dim + hidden_dim)) ** 0.5
        self.W_r = torch.randn(hidden_dim, hidden_dim + input_dim) * scale
        self.W_z = torch.randn(hidden_dim, hidden_dim + input_dim) * scale
        self.W_h = torch.randn(hidden_dim, hidden_dim + input_dim) * scale
        self.b_r = torch.zeros(hidden_dim)
        self.b_z = torch.zeros(hidden_dim)
        self.b_h = torch.zeros(hidden_dim)
        self.W_y = torch.randn(output_dim, hidden_dim) * (2.0 / (hidden_dim + output_dim)) ** 0.5
        self.b_y = torch.zeros(output_dim)

    def forward(self, X: torch.Tensor) -> dict:
        """
        Returns a dictionary with outputs of shape (N, T, O) and final_hidden_state of shape (N, H), both with the dtype of X.
        """
        batch, steps, _ = X.shape
        hidden = torch.zeros(batch, self.hidden_dim, dtype = X.dtype)
        outputs = list()

        for step in range(steps):
            x_t = X[:, step , :]
            features = torch.cat([hidden, x_t], dim = - 1)
            reset = torch.sigmoid(features @ self.W_r.T + self.b_r)
            update = torch.sigmoid(features @ self.W_z.T + self.b_z)
            c_features = torch.cat([reset * hidden, x_t], dim = -1)
            c = torch.tanh(c_features @ self.W_h.T + self.b_h)
            hidden = update * hidden + ( 1.0 - update) * c
            outputs.append(hidden @ self.W_y.T + self.b_y)

        return {
            "outputs" : torch.stack(outputs, dim = 1),
            "final_hidden_state" : hidden
        }
