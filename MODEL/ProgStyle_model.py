
from ARCHI.transformer_encoder import VisionTransformer
from ARCHI.Decoder import Decoder_NN_x16,Decoder_NN
from ARCHI.PFTSTV1 import PFTSTv1
from ARCHI.PFTSTV2_shareweight import PFTST_V2_SHAREDWEIGHT
import torch.nn as nn

class ProgStyle(nn.Module):
    def __init__(self,
            ProgStyle_version="v1",
            qkv_bias=True,
            patch_size=8,
            embed_dim=256,

            # for encoder
            in_chans=3,
            depth=3,
            num_heads_enc=8,
            mlp_ratio_enc=2.0,
            drop_rate= 0.0,
            attn_drop_rate= 0.0,

            # for PFT
            num_heads_PFT=8,
            num_topk=[1024, 512, 256,256,128,
                      128, 64,64, 32, 32, 16, 16],
            convffn_kernel_size=5,
            mlp_ratio_dec=2.0,
            norm_layer=nn.LayerNorm
                 ):
        super().__init__()

        self.content_encoder = VisionTransformer(
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads_enc,
            mlp_ratio=mlp_ratio_enc,
            qkv_bias=qkv_bias,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate
        )

        self.style_encoder = VisionTransformer(
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads_enc,
            mlp_ratio=mlp_ratio_enc,
            qkv_bias=qkv_bias,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate
        )


        if ProgStyle_version == "v1":
            # train a high performance version for visualization generation
            self.fusion_model = PFTSTv1(
                embed_dim=embed_dim,
                num_heads=num_heads_PFT,
                num_topk=num_topk,
                convffn_kernel_size=convffn_kernel_size,
                mlp_ratio=mlp_ratio_dec,
                qkv_bias=qkv_bias,
                norm_layer=norm_layer,
            )
        elif ProgStyle_version == "v2":
            self.fusion_model = PFTST_V2_SHAREDWEIGHT(
                embed_dim=embed_dim,
                num_heads=num_heads_PFT,
                num_topk=num_topk,
                convffn_kernel_size=convffn_kernel_size,
                mlp_ratio=mlp_ratio_dec,
                qkv_bias=qkv_bias,
                norm_layer=norm_layer,
            )


        if patch_size == 8:
            self.dec = Decoder_NN(feature_channel=embed_dim)
        elif patch_size == 16:
            self.dec = Decoder_NN_x16(feature_channel=embed_dim)


    def forward(self, content, style, save_attn=False):
        content_f = self.content_encoder(content)
        style_f = self.style_encoder(style)


        feat_cs = self.fusion_model(content_f, style_f, save_attn=save_attn)

        Ics = self.dec(feat_cs)


        return Ics


if __name__ == '__main__':
    import torch
    from thop import profile
    import thop

    net = ProgStyle(
        ProgStyle_version="v2",
        qkv_bias=True,
        patch_size=16,

        # for encoder
        in_chans=3,
        embed_dim=256,
        depth=2,
        num_heads_enc=8,
        mlp_ratio_enc=2.0,
        drop_rate=0.0,
        attn_drop_rate=0.0,

        # for PFT
        num_heads_PFT=8,
        num_topk=[256, 256, 128,
                  128, 64, 64, 32, 32, 16, 16],
        # num_topk=[256, 256, 256, 256, 256, 256, 256, 256, 256, 256],
        convffn_kernel_size=5,
        mlp_ratio_dec=2.0,
        norm_layer=nn.LayerNorm
        ).cuda()

    c = torch.randn((1,3,512,512)).cuda()
    s = torch.randn((1,3,512,512)).cuda()
    # out = net.forward(c, s)
    # print(out.shape)
    print(c.shape, s.shape)
    flops, params = thop.profile(net, inputs=(c, s))
    print("GFLOPS: %.4f, Params: %.4f" % (flops / 1e9, params / 1e6))

    exit(123)


    # flops, params = profile(net, (c, s))
    # print('MACs: ', flops, 'params: ', params)
    #
    # print('MACs = ' + str(flops / 1000 ** 3) + 'G')
    # print('Params = ' + str(params / 1000 ** 2) + 'M')
    #
    # model_para = sum(param.numel() for param in net.parameters())
    # print('# MODEL parameters:' + str(model_para / 1000 ** 2) + 'M', '\n')



