import torch
import math

def fade(t):
    return t * t * t * (t * (t * 6 - 15) + 10)

def lerp(a, b, x):
    return a + x * (b - a)

def generate_octave(seed, freq_scale, t_offset, width, height, device):
    torch.manual_seed(seed)
    grid_size = int(1 / freq_scale) + 2
    gradients = torch.randn((grid_size, grid_size, 2), device=device)

    x = torch.linspace(0, grid_size - 1, width, device=device)
    y = torch.linspace(0, grid_size - 1, height, device=device)
    X, Y = torch.meshgrid(x, y, indexing='ij')

    X = X + t_offset[0]
    Y = Y + t_offset[1]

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
    return lerp(nx0, nx1, v)


def generate_fbm_perlin_rgb(width=512, height=512, t=0.0, base_scale=0.02, octaves=4, device='cuda') -> torch.Tensor:
    seeds = [42, 1337, 3141]

    # Create swirling offsets per channel using time
    r = 0.2  # how far the motion wanders in noise space
    t_offsets = [
        (r * math.cos(t * 0.5), r * math.sin(t * 0.6)),
        (r * math.sin(t * 0.8), r * math.cos(t * 0.4 + 0.5)),
        (r * math.cos(t * 0.3 + 1), r * math.sin(t * 0.7 + 0.8))
    ]

    channels = []
    for i in range(3):
        amplitude = 1.0
        frequency = base_scale
        value = torch.zeros((width, height), device=device)

        for o in range(octaves):
            t_ox = t_offsets[i][0] * (2 ** o)
            t_oy = t_offsets[i][1] * (2 ** o)
            noise = generate_octave(seeds[i], frequency, (t_ox, t_oy), width, height, device)
            value += noise * amplitude
            amplitude *= 0.5
            frequency *= 2.0

        value = (value - value.min()) / (value.max() - value.min())
        channels.append(value)

    rgb_tensor = torch.stack(channels, dim=0).unsqueeze(0)  # shape: [1, 3, H, W]
    return rgb_tensor
