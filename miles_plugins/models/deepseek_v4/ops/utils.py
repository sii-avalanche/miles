import torch

try:
    from fast_hadamard_transform import hadamard_transform
except ImportError:
    hadamard_transform = None

_HADAMARD_CACHE: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}


def _get_hadamard_matrix(dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (dim, device, dtype)
    mat = _HADAMARD_CACHE.get(key)
    if mat is None:
        if dim <= 0 or (dim & (dim - 1)) != 0:
            raise ValueError(f"Hadamard rotation requires a power-of-two dimension, got {dim}")
        h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
        while h.shape[0] < dim:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        mat = h.to(dtype=dtype).contiguous()
        _HADAMARD_CACHE[key] = mat
    return mat


def rotate_activation(x: torch.Tensor) -> torch.Tensor:
    """Scaled Hadamard transform used to redistribute activation energy before
    QAT. Consumed by both the attention compressor and the DSA indexer.
    """
    assert x.dtype == torch.bfloat16
    dim = x.size(-1)
    scale = dim**-0.5
    if hadamard_transform is not None:
        return hadamard_transform(x, scale=scale)
    h_mat = _get_hadamard_matrix(dim, x.device, x.dtype)
    return (torch.nn.functional.linear(x, h_mat).float() * scale).to(x.dtype)
