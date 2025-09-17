import torch

def fade(t):
    return t * t * t * (t * (t * 6 - 15) + 10)

def lerp(a, b, x):
    return a + x * (b - a)

def generate_perlin_noise_rgb(width, height, t, scale=0.05, device='cuda'):
    grid_size = int(1 / scale) + 2

    # 3 different noise seeds per channel (could be t offsets or actual gradients)
    seeds = [42, 1337, 9001]
    channels = []

    for i, seed in enumerate(seeds):
        torch.manual_seed(seed)

        # Create gradient vectors
        gradients = torch.randn((grid_size, grid_size, 2), device=device)

        # Grid
        x = torch.linspace(0, grid_size - 1, width, device=device)
        y = torch.linspace(0, grid_size - 1, height, device=device)
        X, Y = torch.meshgrid(x, y, indexing='ij')

        X = X + t + i * 10  # animate each channel differently
        Y = Y + t + i * 15

        xi = X.floor().long()
        yi = Y.floor().long()

        xf = X - xi.float()
        yf = Y - yi.float()

        u = fade(xf)
        v = fade(yf)

        def dot_grid(ix, iy):
            g = gradients[ix % grid_size, iy % grid_size]
            dx = xf - (ix - xi).float()
            dy = yf - (iy - yi).float()
            return g[..., 0] * dx + g[..., 1] * dy

        n00 = dot_grid(xi, yi)
        n10 = dot_grid(xi + 1, yi)
        n01 = dot_grid(xi, yi + 1)
        n11 = dot_grid(xi + 1, yi + 1)

        nx0 = lerp(n00, n10, u)
        nx1 = lerp(n01, n11, u)
        nxy = lerp(nx0, nx1, v)

        # Normalize this channel
        ch = (nxy - nxy.min()) / (nxy.max() - nxy.min())
        channels.append(ch)

    # Stack into RGB
    rgb_tensor = torch.stack(channels, dim=0)  # shape: [3, H, W]
    return rgb_tensor.unsqueeze(0)  # shape: [1, 3, H, W]
