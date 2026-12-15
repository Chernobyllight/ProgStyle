
from typing import Optional

import torch
import torch.nn as nn

class PatchUnEmbed(nn.Module):
    """
    Patch to Image Unembedding
    输入:  [B, N, D]
    输出:  [B, C, H, W]
    """

    def __init__(
        self,
        patch_size: int = 16,
        embed_dim: int = 768,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim


    def forward(self, x: torch.Tensor,H,W) -> torch.Tensor:
        B, N, D = x.shape

        # 恢复成 [B, D, H/P, W/P] 的形状
        x = x.transpose(1, 2).reshape(B, self.embed_dim, H // self.patch_size, W // self.patch_size)

        return x



class PatchEmbedNN(nn.Module):
    """
    Image to Patch Embedding
    输入:  [B, C, H, W]
    输出:  [B, N, D]
    支持任意分辨率，但要求 H 和 W 能被 patch_size 整除
    """
    def __init__(
        self,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        # assert H % self.patch_size == 0 and W % self.patch_size == 0, \
        #     f"Input size ({H}x{W}) must be divisible by patch_size ({self.patch_size})"

        x = self.proj(x)          # [B, D, H/P, W/P]
        x = x.flatten(2)          # [B, D, N]
        x = x.transpose(1, 2)     # [B, N, D]
        return x


class MLP(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: nn.Module = nn.GELU,
        drop: float = 0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=True, dropout=0.0):
        """
        Initialize the Multi-head Self Attention module.

        Args:
            dim (int): Input feature dimension (embed_dim).
            num_heads (int): Number of attention heads.
            qkv_bias (bool): Whether to add bias to Q, K, V (default: True).
            dropout (float): Dropout rate for attention weights.
        """
        super(MultiHeadAttention, self).__init__()

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert dim % num_heads == 0, "dim must be divisible by num_heads"

        # Linear layers for Q, K, V
        self.q_linear = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_linear = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_linear = nn.Linear(dim, dim, bias=qkv_bias)

        # Output linear transformation
        self.out_linear = nn.Linear(dim, dim)

        # Dropout layer for attention weights
        self.attn_drop = nn.Dropout(dropout)

        # Scale factor for the attention scores
        self.scale = self.head_dim ** -0.5

    def forward(self, query, key, value, mask=None):
        """
        Args:
            query (Tensor): Input query tensor with shape (batch_size, seq_len, dim).
            key (Tensor): Input key tensor with shape (batch_size, seq_len, dim).
            value (Tensor): Input value tensor with shape (batch_size, seq_len, dim).
            mask (Tensor, optional): Attention mask with shape (batch_size, seq_len, seq_len).

        Returns:
            Tensor: Output tensor after applying attention with shape (batch_size, seq_len, dim).
        """
        batch_size, seq_len, _ = query.size()

        # Compute Q, K, V
        Query = self.q_linear(query)  # (batch_size, seq_len, dim)
        Key = self.k_linear(key)  # (batch_size, seq_len, dim)
        Value = self.v_linear(value)  # (batch_size, seq_len, dim)


        # Reshape Q, K, V for multi-head attention
        Q = Query.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1,
                                                                                 2)  # (batch_size, num_heads, seq_len, head_dim)
        K = Key.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1,
                                                                                 2)  # (batch_size, num_heads, seq_len, head_dim)
        V = Value.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1,
                                                                                 2)  # (batch_size, num_heads, seq_len, head_dim)

        # Scaled dot-product attention
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # (batch_size, num_heads, seq_len, seq_len)

        # Apply softmax to compute attention weights
        attn_weights = F.softmax(attn_scores, dim=-1)  # (batch_size, num_heads, seq_len, seq_len)

        # Compute output as weighted sum of values
        output0 = torch.matmul(attn_weights, V)  # (batch_size, num_heads, seq_len, head_dim)

        # Concatenate heads and pass through the final linear layer
        output1 = output0.transpose(1, 2).contiguous().view(batch_size, seq_len, self.dim)  # (batch_size, seq_len, dim)
        output1 = self.out_linear(output1)  # (batch_size, seq_len, dim)

        return output1




class EncoderBlockPostNorm(nn.Module):
    """
    Post-Norm Transformer Encoder Block

    结构:
        x = LN(x + MHA(x))
        x = LN(x + MLP(x))
    """
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        mlp_drop: float = 0.0,
    ):
        super().__init__()

        self.attn = MultiHeadAttention(
            dim=dim, num_heads=num_heads
        )

        # self.attn = nn.MultiheadAttention(
        #     embed_dim=dim,
        #     num_heads=num_heads,
        #     dropout=attn_drop,
        #     bias=qkv_bias,
        #     batch_first=True,
        # )
        self.attn_proj_drop = nn.Dropout(proj_drop)
        self.norm1 = nn.LayerNorm(dim)

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            out_features=dim,
            act_layer=nn.GELU,
            drop=mlp_drop,
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # shortcut = x

        attn_out = self.attn(x, x, x)
        x = self.norm1(x + self.attn_proj_drop(attn_out))

        x = self.norm2(x + self.mlp(x))

        # x = x + shortcut

        return x


class VisionTransformer(nn.Module):
    """
    支持可变图像大小的 ViT 风格实现：
    - 去掉绝对位置编码
    - Encoder Block 使用 Post-Norm
    """
    def __init__(
        self,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
    ):
        super().__init__()

        self.embed_dim = embed_dim

        self.patch_embed = PatchEmbedNN(
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )

        self.patch_unembed = PatchUnEmbed(
            patch_size=patch_size,
            embed_dim=embed_dim,
        )



        self.pos_drop = nn.Dropout(p=drop_rate)

        self.blocks = nn.ModuleList([
            EncoderBlockPostNorm(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                attn_drop=attn_drop_rate,
                proj_drop=drop_rate,
                mlp_drop=drop_rate,
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)


    def forward_features(self, x: torch.Tensor) -> torch.Tensor:

        B,C,H,W = x.shape[0],x.shape[1],x.shape[2],x.shape[3]
        x = self.patch_embed(x)   # [B, N, D]


        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)

        x = self.patch_unembed(x,H,W)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_features(x)

        return x

if __name__ == "__main__":
    model = VisionTransformer(
        patch_size=16,
        in_chans=3,
        embed_dim=256,
        depth=2,
        num_heads=8,
        mlp_ratio=2.0,
    ).cuda()

    x1 = torch.randn(2, 3, 224, 224).cuda()
    y1 = model(x1)
    print("224x224 logits:", y1.shape)  # [2, 1000]

    x2 = torch.randn(2, 3, 256, 256).cuda()
    y2 = model(x2)
    print("256x256 logits:", y2.shape)  # [2, 1000]

    x3 = torch.randn(2, 3, 320, 192).cuda()
    y3 = model(x3)
    print("320x192 logits:", y3.shape)  # [2, 1000]