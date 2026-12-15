
from math import sqrt
import torch.nn as nn

import pytorch_lightning as pl
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from torchvision.utils import make_grid

from MODEL.ProgStyle_model import ProgStyle

from LOSS.losses import Integration_loss


class LightningModel(pl.LightningModule):
    def __init__(self,
                 # model setting
                 ProgStyle_version="v1", # v1: independent weights. v2: shared weights.
                 qkv_bias=True,
                 patch_size=8,

                 # for encoder
                 in_chans=3,
                 embed_dim=256,
                 depth=3,
                 num_heads_enc=8,
                 mlp_ratio_enc=2.0,
                 drop_rate=0.0,
                 attn_drop_rate=0.0,

                 # for PFT
                 num_heads_PFT=8,
                 num_topk=[1024, 512, 256, 256, 128,
                           128, 64, 64, 32, 32, 16, 16],
                 convffn_kernel_size=5,
                 mlp_ratio_dec=2.0,
                 norm_layer=nn.LayerNorm,




                 # loss setting
                 style_weight=7.0,
                 content_weight=7.0,
                 lambda1=70.0, lambda2=1.0,

                 lr=0.0001,
                 lr_decay=0.00001,
                 **_):
        super().__init__()
        self.validation_step_outputs = []
        self.save_hyperparameters()

        self.lr = lr
        self.lr_decay = lr_decay
        self.style_weight = style_weight
        self.content_weight = content_weight
        self.lambda1 = lambda1
        self.lambda2 = lambda2

        # Style loss
        self.loss_func = Integration_loss()

        # Model
        self.model = ProgStyle(
                # model setting
                ProgStyle_version=ProgStyle_version,
                qkv_bias=qkv_bias,
                patch_size=patch_size,

                # for encoder
                in_chans=in_chans,
                embed_dim=embed_dim,
                depth=depth,
                num_heads_enc=num_heads_enc,
                mlp_ratio_enc=mlp_ratio_enc,
                drop_rate=drop_rate,
                attn_drop_rate=attn_drop_rate,

                # for PFT
                num_heads_PFT=num_heads_PFT,
                num_topk=num_topk,
                convffn_kernel_size=convffn_kernel_size,
                mlp_ratio_dec=mlp_ratio_dec,
                norm_layer=norm_layer,
            )


    def forward(self, content, style, save_attn=False):
        return self.model(content, style, save_attn)

    def training_step(self, batch, batch_idx):
        current_lr = self.optimizers().param_groups[0]['lr']
        # self.log('lr', current_lr)  # 记录到日志
        print(f"Step {batch_idx}, LR = {current_lr}")
        return self.shared_step(batch, 'train_model')

    def validation_step(self, batch, batch_idx):
        return self.shared_step(batch, 'val')

    def shared_step(self, batch, step):

        content, style = batch['content'], batch['style']

        Ics = self.model(content,style)

        output_Icc = self.model(content,content)
        output_Iss = self.model(style, style)

        content_loss, style_loss, identity_loss1, identity_loss2 = self.loss(Ics, output_Icc, output_Iss, content,
                                                                             style)

        self.log(rf'id_loss1', identity_loss1.item(), prog_bar=step == 'train_model')
        self.log(rf'id_loss2', identity_loss2.item(), prog_bar=step == 'train_model')

        # Log metrics
        self.log(rf'loss_style', style_loss.item(), prog_bar=step == 'train_model')
        self.log(rf'loss_content', content_loss.item(), prog_bar=step == 'train_model')
        # print('loss_style', style_loss.item(),'------','loss_content', content_loss.item())

        # Return output only for validation step
        if step == 'val':
            self.validation_step_outputs.append({
                'loss': content_loss + style_loss + identity_loss1 + identity_loss2,
                'output': Ics,
                'content': content,
                'style': style
            })

            return {
                'loss': content_loss + style_loss + identity_loss1 + identity_loss2,
                'output': Ics,
            }

        return content_loss + style_loss + identity_loss1 + identity_loss2

    def on_validation_epoch_end(self):
        outputs = self.validation_step_outputs
        if self.global_step == 0:
            return

        with torch.no_grad():
            imgs = [x['output'] for x in outputs]
            imgs = [img for triple in imgs for img in triple]
            nrow = int(sqrt(len(imgs)))
            grid = make_grid(imgs, nrow=nrow, padding=0)
            logger = self.logger.experiment
            logger.add_image(rf'val_img', grid, global_step=self.global_step + 1)
            self.validation_step_outputs = []

    def loss(self, Ics, output_Icc, output_Iss, content, style):
        content_loss, style_loss, id1_loss, id2_loss = self.loss_func(Ics, output_Icc, output_Iss, content, style)

        return self.content_weight * content_loss, self.style_weight * style_loss, self.lambda1 * id1_loss, self.lambda2 * id2_loss

    def configure_optimizers(self):
        optimizer = Adam(self.parameters(), lr=self.lr)

        print("lr_decay:", self.lr_decay)
        def lr_lambda(iter):
            return 1 / (1 + self.lr_decay * iter)

        lr_scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                "scheduler": lr_scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
