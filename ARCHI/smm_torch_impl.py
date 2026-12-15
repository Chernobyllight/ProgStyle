import torch

def smm_qmk_torch(A: torch.Tensor, B: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """
    Pure PyTorch implementation of SMM_QmK.

    Args:
        A:     (Batch, N, C)
        B:     (Batch, C, M)
        index: (Batch, N, K), integer indices in [0, M-1]

    Returns:
        out:   (Batch, N, K)
    """
    index = index.long()

    # B -> (Batch, M, C)
    B_t = B.transpose(1, 2)

    # 扩展出 N 维，方便按每个 n 的 index 取局部列
    # B_expand: (Batch, N, M, C)
    B_expand = B_t.unsqueeze(1).expand(-1, A.size(1), -1, -1)

    # local_B: (Batch, N, K, C)
    local_B = torch.gather(
        B_expand,
        dim=2,
        index=index.unsqueeze(-1).expand(-1, -1, -1, B_t.size(-1))
    )

    # A: (Batch, N, C) -> (Batch, N, 1, C)
    # 输出: (Batch, N, K)
    out = (A.unsqueeze(2) * local_B).sum(dim=-1)
    return out


import torch

def smm_amv_torch(A: torch.Tensor, B: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """
    Pure PyTorch implementation of SMM_AmV.

    Args:
        A:     (Batch, N, K)
        B:     (Batch, M, C)
        index: (Batch, N, K), integer indices in [0, M-1]

    Returns:
        out:   (Batch, N, C)
    """
    index = index.long()

    # 把 B 扩展到 N 维，方便每个 query/token 按自己的 index 取局部 value
    # B_expand: (Batch, N, M, C)
    B_expand = B.unsqueeze(1).expand(-1, A.size(1), -1, -1)

    # local_B: (Batch, N, K, C)
    local_B = torch.gather(
        B_expand,
        dim=2,
        index=index.unsqueeze(-1).expand(-1, -1, -1, B.size(-1))
    )

    # A: (Batch, N, K) -> (Batch, N, K, 1)
    # 加权求和后得到: (Batch, N, C)
    out = (A.unsqueeze(-1) * local_B).sum(dim=2)

    return out