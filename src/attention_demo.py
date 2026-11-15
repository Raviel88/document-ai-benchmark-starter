"""Verify a hand-written scaled dot-product attention against PyTorch SDPA."""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def attention_from_scratch(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    scale = math.sqrt(query.size(-1))
    scores = torch.matmul(query, key.transpose(-2, -1)) / scale
    weights = torch.softmax(scores, dim=-1)
    return torch.matmul(weights, value)


def main() -> None:
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    query = torch.randn(2, 4, 16, 32, device=device)
    key = torch.randn(2, 4, 16, 32, device=device)
    value = torch.randn(2, 4, 16, 32, device=device)

    reference = attention_from_scratch(query, key, value)
    pytorch = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0)
    max_error = (reference - pytorch).abs().max().item()

    print(f"Device: {device}")
    print(f"Maximum absolute difference: {max_error:.8g}")
    torch.testing.assert_close(reference, pytorch, rtol=1e-5, atol=1e-6)
    print("PASS: hand-written attention matches PyTorch SDPA within tolerance.")


if __name__ == "__main__":
    main()
