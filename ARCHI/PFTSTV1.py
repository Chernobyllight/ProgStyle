import math
import torch
import torch.nn as nn
from ARCHI.smm_torch_impl import smm_qmk_torch, smm_amv_torch
import os
import numpy as np

class PatchEmbedv2(nn.Module):
    r""" Image to Patch Embedding

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)  # b Ph*Pw c
        return x


class PatchEmbed(nn.Module):
    r""" Image to Patch Embedding

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, embed_dim=None, norm_layer=None):
        super().__init__()
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)  # b Ph*Pw c
        if self.norm is not None:
            x = self.norm(x)
        return x


class PatchUnEmbed(nn.Module):
    r""" Image to Patch Unembedding

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self):
        super().__init__()


    def forward(self, x, x_size,embedding_ch):
        x = x.transpose(1, 2).view(x.shape[0], embedding_ch, x_size[0], x_size[1])  # b Ph*Pw c
        return x





class dwconv(nn.Module):
    def __init__(self, hidden_features, kernel_size=5):
        super(dwconv, self).__init__()
        self.depthwise_conv = nn.Sequential(
            nn.Conv2d(hidden_features, hidden_features, kernel_size=kernel_size, stride=1,
                      padding=(kernel_size - 1) // 2, dilation=1,
                      groups=hidden_features), nn.GELU())
        self.hidden_features = hidden_features

    def forward(self, x, x_size):
        x = x.transpose(1, 2).view(x.shape[0], self.hidden_features, x_size[0], x_size[1]).contiguous()  # b Ph*Pw c
        x = self.depthwise_conv(x)
        x = x.flatten(2).transpose(1, 2).contiguous()
        return x

class ConvFFN(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, kernel_size=5, act_layer=nn.GELU):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.dwconv = dwconv(hidden_features=hidden_features, kernel_size=kernel_size)
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x, x_size):
        x = self.fc1(x)
        x = self.act(x)
        x = x + self.dwconv(x, x_size)
        x = self.fc2(x)
        return x



class GlobalAttentionPFAv2(nn.Module):
    r"""
    Standard Multi-head Self-Attention with PFA and top-k sparsification.

    Args:
        dim (int): Number of input channels.
        layer_id (int): Index of the current layer in the network.
        num_heads (int): Number of attention heads.
        num_topk (tuple[int] or list[int]): Number of top-k attention values retained for sparsity.
    """

    def __init__(self, dim, num_heads,  qkv_bias=True):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.qkv_bias = qkv_bias

        head_dim = dim // num_heads
        assert dim % num_heads == 0, "dim must be divisible by num_heads"

        self.scale = head_dim ** -0.5
        self.eps = 1e-20

        self.proj = nn.Linear(dim, dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, qc,kvs, pfa_values=None, pfa_indices=None,selftopk=-1, save_attn=False,topk_index=-1):
        r"""
        Args:
            qkvp (Tensor):
                Input tensor containing query, key, value tokens, and optional LePE
                with shape (b, n, 4c), i.e. [q, k, v, v_lepe].
                If you do not want LePE, you can pass zeros in the last c channels.

            pfa_values (Tensor or None):
                Precomputed attention values for Progressive Focusing Attention (PFA).

            pfa_indices (Tensor or None):
                Index tensor for PFA, indicating which attention values are retained.

        Returns:
            x (Tensor): Output tensor with shape (b, n, c)
            pfa_values (Tensor or None): Updated PFA attention values
            pfa_indices (Tensor or None): Updated PFA attention indices
        """
        b, m, c2 = kvs.shape
        c = c2 // 2
        assert c == self.dim, f"Expected dim={self.dim}, but got c={c}"

        kvs = kvs.reshape(b, m, 2, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kvs[0], kvs[1]  # [b, h, n, d]

        b, n, c = qc.shape
        q = qc.reshape(b, n, 1, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q = q[0]
        q = q * self.scale

        # ---------------------------------------------------------------------
        # Dense attention branch: full global attention
        # ---------------------------------------------------------------------
        if pfa_indices[0] is None:
            attn = q @ k.transpose(-2, -1)   # [b, h, n, n]

        # ---------------------------------------------------------------------
        # Sparse attention branch: compute attention only on selected top-k keys
        # ---------------------------------------------------------------------
        else:
            topk = pfa_indices[0].shape[-1]
            q_ = q.contiguous().view(b * self.num_heads, n, c // self.num_heads)                     # [bh, n, d]
            k_ = k.contiguous().view(b * self.num_heads, m, c // self.num_heads).transpose(-2, -1)  # [bh, d, n]
            smm_index = pfa_indices[0].view(b * self.num_heads, n, topk).int()                          # [bh, n, k]

            # Sparse QK^T
            attn = smm_qmk_torch(q_, k_, smm_index).view(b, self.num_heads, n, topk)                 # [b, h, n, k]

        # ---------------------------------------------------------------------
        # Softmax
        # ---------------------------------------------------------------------
        if not self.training:
            attn = torch.softmax(attn, dim=-1, out=attn)
        else:
            attn = self.softmax(attn)
        # ---------------------------------------------------------------------
        # Progressive Focusing Attention (PFA)
        # ---------------------------------------------------------------------
        if pfa_values[0] is not None:
            if not self.training:
                attn.mul_(pfa_values[0])
                attn.add_(self.eps)
                denom = attn.sum(dim=-1, keepdim=True).add_(self.eps)
                attn.div_(denom)
            else:
                attn = (attn * pfa_values[0])
                attn = (attn + self.eps) / (attn.sum(dim=-1, keepdim=True) + self.eps)

        # ---------------------------------------------------------------------
        # Top-k sparsification
        # ---------------------------------------------------------------------
        # print(selftopk)
        if selftopk < m:
            topk_values, topk_indices = torch.topk(attn, selftopk, dim=-1, largest=True, sorted=False)
            attn = topk_values

            if pfa_indices[0] is not None:
                pfa_indices[0] = torch.gather(pfa_indices[0], dim=-1, index=topk_indices)
            else:
                pfa_indices[0] = topk_indices
        # Save current attention map for next PFA step
        pfa_values[0] = attn



        if save_attn == True:
            # Save the attention map as a .npy file for visualization or further analysis
            # Scatter the attention values back to their original indices
            # attn_npy has shape (batch_size * num_windows, num_heads, n, n)
            if pfa_indices[0] is None:
                attn_npy = attn
            else:
                attn_npy = torch.zeros((b, self.num_heads, n, m), device=attn.device).scatter(-1, pfa_indices[0], attn)
            # Define the path where the attention map will be saved
            attention_save_path = f"./results/Attention_map/PFT_light_attention_map_w32_L{topk_index}.npy"
            os.makedirs("./results/Attention_map", exist_ok=True)
            # Save the attention map only if the file does not already exist to avoid overwriting
            if not os.path.exists(attention_save_path):
                np.save(attention_save_path, attn_npy.cpu().detach().numpy())






        # ---------------------------------------------------------------------
        # Attention @ V
        # ---------------------------------------------------------------------
        if pfa_indices[0] is None:
            # dense A @ V
            x = (attn @ v).transpose(1, 2).reshape(b, n, c)
        else:
            # sparse A @ V
            topk = pfa_indices[0].shape[-1]
            attn_ = attn.view(b * self.num_heads, n, topk)                               # [bh, n, k]
            v_ = v.contiguous().view(b * self.num_heads, m, c // self.num_heads)         # [bh, n, d]
            smm_index = pfa_indices[0].view(b * self.num_heads, n, topk).int()              # [bh, n, k]

            x = (
                smm_amv_torch(attn_, v_, smm_index)
                .view(b, self.num_heads, n, c // self.num_heads)
            ).transpose(1, 2).reshape(b, n, c)

        if not self.training:
            del q, k, v
            torch.cuda.empty_cache()

        # print(x)
        x = self.proj(x)
        # print(x.shape)
        # exit(123)
        return x, pfa_values, pfa_indices




class PFTransformerLayer(nn.Module):
    r"""
    PFT Transformer Layer

    Args:
        dim (int): Number of input channels.
        idx (int): Layer index.
        num_heads (int): Number of attention heads.
        num_topk (tuple(int)): Number of top-k attention values retained in different layers during attention computation.
        shift_size (int): Shift size for SW-MSA.
        convffn_kernel_size (int): Convolutional kernel size for ConvFFN.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self,
                 dim,
                 num_heads,
                 convffn_kernel_size,
                 mlp_ratio,
                 qkv_bias=True,
                 act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm,
                 ):
        super().__init__()

        self.dim = dim
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.convffn_kernel_size = convffn_kernel_size
        self.softmax = nn.Softmax(dim=-1)
        self.lrelu = nn.LeakyReLU()
        self.sigmoid = nn.Sigmoid()

        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)

        self.wq = nn.Linear(dim, 1 * dim, bias=qkv_bias)
        self.wkv = nn.Linear(dim, 2 * dim, bias=qkv_bias)

        self.attn_global = GlobalAttentionPFAv2(
            self.dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
        )


        mlp_hidden_dim = int(dim * mlp_ratio)
        self.convffn = ConvFFN(in_features=dim, hidden_features=mlp_hidden_dim, kernel_size=convffn_kernel_size,act_layer=act_layer)

    def forward(self, x, style, pfa_list, x_size,selftopk, topk_index, save_attn=False):
        pfa_values, pfa_indices = pfa_list[0], pfa_list[1]
        h, w = x_size
        b, n, c = x.shape
        c4 = 4 * c

        shortcut = x

        x_q = self.wq(x)
        style_kv = self.wkv(style)

        attn, pfa_values, pfa_indices = self.attn_global(x_q, style_kv, pfa_values=pfa_values, pfa_indices=pfa_indices,
                                                         selftopk=selftopk,save_attn=save_attn,topk_index=topk_index)
        x_win = attn.reshape(b, h, w, c)

        x = shortcut + x_win.view(b, n, c)
        x = self.norm1(x)

        # FFN
        x = x + self.convffn(x, x_size)
        x = self.norm2(x)

        pfa_list = [pfa_values, pfa_indices]
        return x, pfa_list




class BasicBlock(nn.Module):
    """ A basic PFT Block for one stage.

    Args:
        dim (int): Number of input channels.
        idx (int): Block index.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        num_topk (tuple(int)): Number of top-k attention values retained in different layers during attention computation.
        convffn_kernel_size (int): Convolutional kernel size for ConvFFN.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
    """

    def __init__(self,
                 dim,
                 num_heads,
                 # num_topk,
                 convffn_kernel_size,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 norm_layer=nn.LayerNorm,
                 ):

        super().__init__()
        self.dim = dim

        self.layers = nn.ModuleList()
        self.layers.append(
            PFTransformerLayer(
                dim=dim,
                num_heads=num_heads,
                convffn_kernel_size=convffn_kernel_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                norm_layer=norm_layer,
            )
        )

    def forward(self, x, style, pfa_list, x_size, topk, topk_index, save_attn=False):
        for layer in self.layers:
            x, pfa_list = layer(x, style, pfa_list, x_size, topk,topk_index,save_attn=save_attn)
        return x, pfa_list


class Upsample(nn.Sequential):
    """Upsample module.

    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.
    """

    def __init__(self, scale, num_feat):
        m = []
        self.scale = scale
        self.num_feat = num_feat
        if (scale & (scale - 1)) == 0:  # scale = 2^n
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                # m.append(nn.Conv2d(num_feat, 4 * num_feat, 5, 1, 2))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            # m.append(nn.Conv2d(num_feat, 9 * num_feat, 5, 1, 2))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} is not supported. Supported scales: 2^n and 3.')
        super(Upsample, self).__init__(*m)



class PFTSTv1(nn.Module):
    r""" PFT
        A PyTorch impl of : `Progressive Focused Transformer for Single Image Super-Resolution`.

    Args:
        img_size (int | tuple(int)): Input image size. Default 64
        patch_size (int | tuple(int)): Patch size. Default: 1
        in_chans (int): Number of input image channels. Default: 3
        embed_dim (int): Patch embedding dimension. Default: 96
        depths (tuple(int)): Depth of each Swin Transformer layer.
        num_heads (tuple(int)): Number of attention heads in different layers.
        num_topk (tuple(int)): Number of top-k attention values retained in different layers during attention computation.
                        This controls the sparsity of the attention map, keeping only the most relevant attention scores for further processing.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 2
        qkv_bias (bool): If True, add a learnable bias to query, key, value. Default: True
        norm_layer (nn.Module): Normalization layer. Default: nn.LayerNorm.
        ape (bool): If True, add absolute position embedding to the patch embedding. Default: False
        upscale: Upscale factor. 2/3/4/8 for image SR, 1 for denoising and compress artifact reduction
        img_range: Image range. 1. or 255.
        upsampler: The reconstruction reconstruction module. 'pixelshuffle'/'pixelshuffledirect'/'nearest+conv'/None
        resi_connection: The convolutional block before residual connection. '1conv'/'3conv'
    """

    def __init__(self,
                 embed_dim=256, # important
                 num_heads=4, # important
                 num_topk=[1024, 512,
                           256, 128,
                           64, 32], # important
                 convffn_kernel_size=5,
                 mlp_ratio=2.,
                 qkv_bias=True,
                 norm_layer=nn.LayerNorm,
                 ):
        super().__init__()
        print("init PTFST v1 version")
        # ------------------------- 1, shallow feature extraction ------------------------- #
        # self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)

        # ------------------------- 2, deep feature extraction ------------------------- #
        self.num_layers = len(num_topk)
        self.layer_id = 0
        self.embed_dim = embed_dim
        self.num_features = embed_dim
        self.mlp_ratio = mlp_ratio
        self.num_topk = num_topk

        # split image into non-overlapping patches
        self.patch_embed = PatchEmbed()


        # merge non-overlapping patches into image
        self.patch_unembed = PatchUnEmbed()


        # build Residual Adaptive Token Dictionary Blocks (PFTB)
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = BasicBlock(
                dim=embed_dim,
                num_heads=num_heads,
                # num_topk=num_topk,
                convffn_kernel_size=convffn_kernel_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                norm_layer=norm_layer,
            )
            self.layers.append(layer)

        self.norm = norm_layer(self.num_features)

        self.conv_after_body = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1), nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0), nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1))

    def forward_features(self, x, style, save_attn=False):

        x_size = (x.shape[2], x.shape[3])
        embedding_ch = x.shape[1]

        # Define progressive focusing attention (PFA) values and their corresponding indices
        pfa_values = [None, None]
        pfa_indices = [None, None]
        pfa_list = [pfa_values, pfa_indices]

        x = self.patch_embed(x)
        style = self.patch_embed(style)


        topk_index = -1
        for layer in self.layers:
            topk_index += 1
            topk = self.num_topk[topk_index]
            x, pfa_list = layer(x, style, pfa_list, x_size, topk, topk_index, save_attn=save_attn)

        x = self.patch_unembed(x, x_size,embedding_ch)

        return x

    def forward(self, x, style, save_attn=False):

        x = self.forward_features(x, style,save_attn=save_attn)
        x = self.conv_after_body(x)


        return x


if __name__ == '__main__':
    img_size_h = 64
    img_size_w = 64
    model = PFTSTv1(
        embed_dim=8,
        num_heads=2,
        num_topk=[512, 512,
                      256, 128,
                      64, 32],
        convffn_kernel_size=7,
        mlp_ratio=2,
    )



    # # Test
    img_size_h_style, img_size_w_style = 32,32
    style_emb = torch.randn([1, 8, img_size_h_style, img_size_w_style])
    _input = torch.randn([1, 8, img_size_h, img_size_w])
    output = model(_input,style_emb)[0]
    print(output.shape)

