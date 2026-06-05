import torch
import numpy as np

class LinearNoiseScheduler:
    r"""
    Class for the linear noise scheduler that is used in DDPM.
    """

    def __init__(self, num_timesteps, beta_start, beta_end):
        self.num_timesteps = num_timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.betas = (
            torch.linspace(beta_start ** 0.5, beta_end ** 0.5, num_timesteps) ** 2
        )
        self.alphas = 1. - self.betas
        self.alpha_cum_prod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_cum_prod = torch.sqrt(self.alpha_cum_prod)
        self.sqrt_one_minus_alpha_cum_prod = torch.sqrt(1 - self.alpha_cum_prod)

    def add_noise(self, original, noise, t):
        r"""
        Forward method for diffusion
        """
        original_shape = original.shape
        batch_size = original_shape[0]

        sqrt_alpha_cum_prod = self.sqrt_alpha_cum_prod.to(original.device)[t].reshape(batch_size)
        sqrt_one_minus_alpha_cum_prod = self.sqrt_one_minus_alpha_cum_prod.to(original.device)[t].reshape(batch_size)

        for _ in range(len(original_shape) - 1):
            sqrt_alpha_cum_prod = sqrt_alpha_cum_prod.unsqueeze(-1)
            sqrt_one_minus_alpha_cum_prod = sqrt_one_minus_alpha_cum_prod.unsqueeze(-1)

        return (sqrt_alpha_cum_prod.to(original.device) * original
                + sqrt_one_minus_alpha_cum_prod.to(original.device) * noise)

    def sample_prev_timestep(self, xt, noise_pred, t):
        r"""
        Use the noise prediction by model to get xt-1 using xt and the noise predicted
        """
        batch_size = xt.shape[0]
        device = xt.device

        # Reshape for broadcasting with [batch_size, channels, height, width]
        sqrt_one_minus_alpha_cum_prod = self.sqrt_one_minus_alpha_cum_prod.to(device)[t].view(batch_size, 1, 1, 1)
        sqrt_alpha_cum_prod = self.sqrt_alpha_cum_prod.to(device)[t].view(batch_size, 1, 1, 1)
        alpha_cum_prod = self.alpha_cum_prod.to(device)[t].view(batch_size, 1, 1, 1)
        betas = self.betas.to(device)[t].view(batch_size, 1, 1, 1)
        alphas = self.alphas.to(device)[t].view(batch_size, 1, 1, 1)

        # Predict x0
        x0 = (xt - sqrt_one_minus_alpha_cum_prod * noise_pred) / sqrt_alpha_cum_prod
        x0 = torch.clamp(x0, -1., 1.)

        # Compute mean of x_{t-1}
        mean = xt - (betas * noise_pred) / sqrt_one_minus_alpha_cum_prod
        mean = mean / torch.sqrt(alphas)

        if t.min() == 0:
            return mean, x0
        else:
            alpha_cum_prod_prev = self.alpha_cum_prod.to(device)[t - 1].view(batch_size, 1, 1, 1)
            variance = (1 - alpha_cum_prod_prev) / (1.0 - alpha_cum_prod) * betas
            sigma = variance ** 0.5
            z = torch.randn_like(xt)
            return mean + sigma * z, x0

if __name__ == "__main__":
    # Test
    scheduler = LinearNoiseScheduler(1000, 0.0001, 0.02)
    xt = torch.randn(2, 3, 32, 32)
    noise_pred = torch.randn(2, 3, 32, 32)
    t = torch.tensor([999, 999])
    x_prev, x0 = scheduler.sample_prev_timestep(xt, noise_pred, t)
    print(f"x_prev shape: {x_prev.shape}")  # Should be [2, 3, 32, 32]