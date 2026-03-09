import os
import sys

import torch.nn.functional as F
from einops import rearrange

from monai.networks.blocks import PatchEmbed, UnetOutBlock, UnetrBasicBlock, UnetrUpBlock
from mamba_ssm.modules.mamba_simple import Mamba

import torch
from torch import nn
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager, ConfigurationManager



class nnUNetTrainerDualNorm(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        ""
        super().__init__(plans, configuration, fold, dataset_json, device=device)

        self.enable_deep_supervision = False

        self.num_epochs = 1500
    def build_network_architecture(self, plans_manager, dataset_json, configuration_manager,
                                   num_input_channels, num_segmentation_heads, enable_deep_supervision=True):
        ""
        if hasattr(self, 'configuration_manager'):
            cfg = self.configuration_manager
            if isinstance(cfg, list):
                cfg = cfg[0]
        else:
            print("Error: self.configuration_manager not found.")
            cfg = None

        if cfg is not None and hasattr(cfg, 'configuration'):
            config_dict = cfg.configuration

            unet_base_features = config_dict.get('UNet_base_num_features', 32)

            spacing = config_dict.get('spacing', [1.0, 1.0, 1.0])
        else:
            print("Warning: Using fallback configuration values.")
            unet_base_features = 32
            spacing = [1.0, 1.0, 1.0]

        if spacing[0] > 3 * spacing[1]:
            custom_patch_size = (1, 2, 2)
        else:
            custom_patch_size = (2, 2, 2)

        num_classes = num_segmentation_heads

        target_base_channels = int(unet_base_features * 1.5)

        print(f"Building DualNorm with:")
        print(f" - in_channels: {num_input_channels}")
        print(f" - out_classes: {num_classes}")
        print(f" - base_channels: {target_base_channels}")
        print(f" - patch_size: {custom_patch_size}")

        network = DualNorm(
            in_channels=num_input_channels,
            out_channels=num_classes,
            base_channels=target_base_channels,
            patch_size=custom_patch_size,
        )

        return network
    def set_deep_supervision_enabled(self, enabled: bool):
        ""
        pass

    def on_train_epoch_start(self):
        super().on_train_epoch_start()

        current_lr = self.optimizer.param_groups[0]['lr']
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = current_lr

        self.logger.log('lrs', current_lr, self.current_epoch)

    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end(train_outputs)
def window_partition(x, window_size):
   B, D, H, W, C = x.shape
   wd, wh, ww = window_size
   x = x.view(
       B,
       D // wd, wd,
       H // wh, wh,
       W // ww, ww,
       C
   )
   x = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()
   windows = x.view(-1, wd * wh * ww, C)
   return windows


def window_reverse(windows, window_size, B, D, H, W, C):
   wd, wh, ww = window_size
   x = windows.view(
       B,
       D // wd,
       H // wh,
       W // ww,
       wd, wh, ww,
       C
   )
   x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous()
   x = x.view(B, D, H, W, C)
   return x


class DropPath(nn.Module):
   def __init__(self, drop_prob=0.):
       super().__init__()
       self.drop_prob = drop_prob

   def forward(self, x):
       if self.drop_prob == 0. or not self.training:
           return x
       keep_prob = 1 - self.drop_prob
       shape = (x.shape[0],) + (1,) * (x.ndim - 1)
       random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
       random_tensor.floor_()
       return x.div(keep_prob) * random_tensor


class Scale(nn.Module):
   def __init__(self, dim, init_value=1e-6):
       super().__init__()
       self.scale = nn.Parameter(init_value * torch.ones(1, 1, dim))

   def forward(self, x):
       return x * self.scale


class Mlp(nn.Module):
   def __init__(self, dim, hidden_dim=None, drop=0.):
       super().__init__()
       hidden_dim = hidden_dim or dim * 4
       self.fc1 = nn.Linear(dim, hidden_dim)
       self.act = nn.GELU()
       self.fc2 = nn.Linear(hidden_dim, dim)
       self.drop = nn.Dropout(drop)

   def forward(self, x):
       x = self.fc1(x)
       x = self.act(x)
       x = self.drop(x)
       x = self.fc2(x)
       x = self.drop(x)
       return x


class ClassMamba(nn.Module):
   def __init__(
       self,
       dim,
       d_state=16,
       d_conv=4,
       expand=2,
       dt_rank="auto",
       dt_min=0.001,
       dt_max=0.1,
       dt_init="random",
       dt_scale=1.0,
       dt_init_floor=1e-4,
       conv_bias=True,
       bias=False,
       use_fast_path=True,
       drop=0.,
       num_heads=8,
       qkv_bias=False,
       **kwargs
   ):
       super().__init__()
       self.dim = dim
       self.q = nn.Linear(dim, dim, bias=qkv_bias)
       self.mamba = Mamba(
           d_model=dim,
           d_state=d_state,
           d_conv=d_conv,
           expand=expand,
           dt_rank=dt_rank,
           dt_min=dt_min,
           dt_max=dt_max,
           dt_init=dt_init,
           dt_scale=dt_scale,
           dt_init_floor=dt_init_floor,
           conv_bias=conv_bias,
           bias=bias,
           use_fast_path=use_fast_path,
       )
       self.proj = nn.Linear(dim, dim)
       self.dropout = nn.Dropout(drop)

   def forward(self, x, inference_params=None):
       cls_token = x[:, :1, :]
       patch_tokens = x[:, 1:, :]
       q = self.q(cls_token)
       tokens = torch.cat([q, patch_tokens], dim=1)
       tokens = self.mamba(tokens, inference_params=inference_params)
       updated_cls = tokens[:, :1, :]
       updated_cls = self.proj(updated_cls)
       updated_cls = self.dropout(updated_cls)
       out = torch.cat([updated_cls, patch_tokens], dim=1)
       return out


class ClassAttention(nn.Module):
   def __init__(self, dim, num_heads=8, qkv_bias=False, drop=0.):
       super().__init__()
       self.num_heads = num_heads
       self.dim = dim
       head_dim = dim // num_heads
       self.scale = head_dim ** -0.5
       self.q = nn.Linear(dim, dim, bias=qkv_bias)
       self.k = nn.Linear(dim, dim, bias=qkv_bias)
       self.v = nn.Linear(dim, dim, bias=qkv_bias)
       self.proj = nn.Linear(dim, dim)
       self.dropout = nn.Dropout(drop)

   def forward(self, x):
       cls_token = x[:, :1, :]
       tokens = x[:, 1:, :]
       B = x.shape[0]
       q = self.q(cls_token).reshape(B, 1, self.num_heads, self.dim // self.num_heads).transpose(1, 2)
       k = self.k(tokens).reshape(B, -1, self.num_heads, self.dim // self.num_heads).transpose(1, 2)
       v = self.v(tokens).reshape(B, -1, self.num_heads, self.dim // self.num_heads).transpose(1, 2)
       attn = (q @ k.transpose(-2, -1)) * self.scale
       attn = attn.softmax(dim=-1)
       attn = self.dropout(attn)
       out = attn @ v
       out = out.transpose(1, 2).reshape(B, 1, self.dim)
       out = self.proj(out)
       out = self.dropout(out)
       x = torch.cat([out, tokens], dim=1)
       return x



class MetaFormerBlock(nn.Module):
   def __init__(
       self,
       dim,
       token_mixer=ClassAttention,
       mlp=Mlp,
       norm_layer=nn.LayerNorm,
       drop=0.,
       drop_path=0.,
       res_scale_init_value=None,
       prune_ln2_mlp=False,
       prune_ln1_token_mixer=False,
       **token_mixer_kwargs,
   ):
       super().__init__()
       self.prune_ln1_token_mixer = prune_ln1_token_mixer
       self.prune_ln2_mlp = prune_ln2_mlp

       self.norm1 = nn.Identity() if prune_ln1_token_mixer else norm_layer(dim)
       if prune_ln1_token_mixer:
           self.token_mixer = nn.Identity()
       else:
           if token_mixer == ClassMamba:
               d_state = token_mixer_kwargs.pop("d_state", 16)
               self.token_mixer = token_mixer(dim=dim, drop=drop, d_state=d_state, **token_mixer_kwargs)
           elif token_mixer == ClassAttention:
               num_heads = token_mixer_kwargs.pop("num_heads", 12)
               self.token_mixer = token_mixer(dim=dim, drop=drop, num_heads=num_heads, **token_mixer_kwargs)
           else:
               self.token_mixer = token_mixer(dim=dim, drop=drop, **token_mixer_kwargs)

       self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
       self.res_scale1 = Scale(dim=dim, init_value=res_scale_init_value) if res_scale_init_value is not None else nn.Identity()

       self.norm2 = nn.Identity() if prune_ln2_mlp else norm_layer(dim)
       self.mlp = nn.Identity() if prune_ln2_mlp else mlp(dim=dim, drop=drop)
       self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
       self.res_scale2 = Scale(dim=dim, init_value=res_scale_init_value) if res_scale_init_value is not None else nn.Identity()

   def forward(self, x):
       if not self.prune_ln1_token_mixer:
           shortcut = self.token_mixer(self.norm1(x))
           x = x + self.drop_path1(self.res_scale1(shortcut))

       if not self.prune_ln2_mlp:
           shortcut = self.mlp(self.norm2(x))
           x = x + self.drop_path2(self.res_scale2(shortcut))

       return x


class PatchMergingV2(nn.Module):
   def __init__(self, dim, norm_layer=nn.LayerNorm, spatial_dims=3):
       super().__init__()
       self.dim = dim
       self.reduction = nn.Linear(8 * dim, 2 * dim, bias=False)
       self.norm = norm_layer(8 * dim)

   def forward(self, x):
       B, D, H, W, C = x.shape
       pad_input = (D % 2 == 1) or (H % 2 == 1) or (W % 2 == 1)
       if pad_input:
           x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2, 0, D % 2))

       x0 = x[:, 0::2, 0::2, 0::2, :]
       x1 = x[:, 1::2, 0::2, 0::2, :]
       x2 = x[:, 0::2, 1::2, 0::2, :]
       x3 = x[:, 0::2, 0::2, 1::2, :]
       x4 = x[:, 1::2, 0::2, 1::2, :]
       x5 = x[:, 0::2, 1::2, 1::2, :]
       x6 = x[:, 1::2, 1::2, 0::2, :]
       x7 = x[:, 1::2, 1::2, 1::2, :]
       x = torch.cat([x0, x1, x2, x3, x4, x5, x6, x7], dim=-1)
       x = self.norm(x)
       x = self.reduction(x)
       return x


class EncoderStage(nn.Module):
   def __init__(
       self,
       in_channels,
       out_channels,
       num_heads,
       token_mixer,
       num_layers=2,
       drop=0.0,
       drop_path=0.0,
       window_size=(8, 8, 8),
       prune_flags=None,
   ):
       super().__init__()
       self.window_size = window_size
       blocks = []
       for i in range(num_layers):
           if prune_flags is not None and i < len(prune_flags):
               pf = prune_flags[i]
               prune_ln2_mlp = pf.get("prune_ln2_mlp", False)
               prune_ln1_token_mixer = pf.get("prune_ln1_token_mixer", False)
           else:
               prune_ln2_mlp = False
               prune_ln1_token_mixer = False

           block = MetaFormerBlock(
               dim=in_channels,
               token_mixer=token_mixer,
               mlp=Mlp,
               norm_layer=nn.LayerNorm,
               drop=drop,
               drop_path=drop_path,
               res_scale_init_value=1.0,
               num_heads=num_heads,
               prune_ln2_mlp=prune_ln2_mlp,
               prune_ln1_token_mixer=prune_ln1_token_mixer,
               window_size=window_size,
           )
           blocks.append(block)

       self.metaformer = nn.Sequential(*blocks)
       self.patch_merging = PatchMergingV2(dim=in_channels, norm_layer=nn.LayerNorm, spatial_dims=3)

       if out_channels != 2 * in_channels:
           self.channel_proj = nn.Conv3d(2 * in_channels, out_channels, kernel_size=1)
       else:
           self.channel_proj = nn.Identity()

       self.skip_conv = UnetrBasicBlock(
           spatial_dims=3,
           in_channels=in_channels,
           out_channels=in_channels,
           kernel_size=3,
           stride=1,
           norm_name="instance",
           res_block=True,
       )

   def forward(self, x):
       B, C, D, H, W = x.shape
       x = rearrange(x, "b c d h w -> b d h w c")

       wd, wh, ww = self.window_size
       pad_d = (wd - D % wd) % wd
       pad_h = (wh - H % wh) % wh
       pad_w = (ww - W % ww) % ww

       if pad_d > 0 or pad_h > 0 or pad_w > 0:
           x = x.permute(0, 4, 1, 2, 3)
           x = F.pad(x, (0, pad_w, 0, pad_h, 0, pad_d))
           x = x.permute(0, 2, 3, 4, 1)

       B, D_p, H_p, W_p, C = x.shape

       windows = window_partition(x, self.window_size)
       windows = self.metaformer(windows)
       x = window_reverse(windows, self.window_size, B, D_p, H_p, W_p, C)

       if pad_d > 0 or pad_h > 0 or pad_w > 0:
           x = x[:, :D, :H, :W, :].contiguous()

       x_skip = rearrange(x, "b d h w c -> b c d h w")
       x_skip = self.skip_conv(x_skip)

       x_down = self.patch_merging(x)
       x_down = rearrange(x_down, "b d h w c -> b c d h w")
       x_down = self.channel_proj(x_down)

       return x_down, x_skip
class DualNormPatchEmbed(nn.Module):
    ""

    def __init__(
            self,
            patch_size=2,
            in_chans=1,
            embed_dim=48,
            norm_layer=nn.LayerNorm,
            spatial_dims=3,
    ):
        super().__init__()

        if isinstance(patch_size, int):
            patch_size = (patch_size,) * spatial_dims
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.spatial_dims = spatial_dims

        self.patch_vol = in_chans
        for p in self.patch_size:
            self.patch_vol *= p


        self.norm0 = norm_layer(self.patch_vol)

        self.proj = nn.Linear(self.patch_vol, embed_dim)

        if norm_layer is not None:
            self.norm1 = norm_layer(embed_dim)
        else:
            self.norm1 = None

    def forward(self, x):
        # x shape: (B, C, D, H, W)
        x_shape = x.size()
        if self.spatial_dims == 3:
            _, _, d, h, w = x_shape
            pd, ph, pw = self.patch_size
            pad_w = (pw - w % pw) % pw
            pad_h = (ph - h % ph) % ph
            pad_d = (pd - d % pd) % pd

            if pad_d > 0 or pad_h > 0 or pad_w > 0:
                x = F.pad(x, (0, pad_w, 0, pad_h, 0, pad_d))

        B, C, D, H, W = x.shape
        pd, ph, pw = self.patch_size

        out_d, out_h, out_w = D // pd, H // ph, W // pw


        # "b c (d pd) (h ph) (w pw) -> b (d h w) (pd ph pw c)"
        x = rearrange(x,
                      'b c (d pd) (h ph) (w pw) -> b (d h w) (pd ph pw c)',
                      pd=pd, ph=ph, pw=pw)

        x = self.norm0(x)

        x = self.proj(x)

        if self.norm1 is not None:
            x = self.norm1(x)

        # [Step E] Reshape back to (B, Embed, D, H, W) for SlimFormer
        x = rearrange(x,
                      'b (d h w) c -> b c d h w',
                      d=out_d, h=out_h, w=out_w)

        return x


# -------------------------------------------------------------------------
# -------------------------------------------------------------------------

class DualNorm(nn.Module):
    def __init__(
            self,
            in_channels=1,
            out_channels=35,
            patch_size=2,
            base_channels=48,
            num_heads=(4, 8, 16, 32),
            token_mixer=ClassMamba,
            drop=0.2,
            drop_path=0.2,
            metaformer_layers=[2, 2, 2],
            prune_flags_list=None,
    ):
        super().__init__()

        patch_size_tuple = (patch_size, patch_size, patch_size) if isinstance(patch_size, int) else patch_size

        self.patch_embed = DualNormPatchEmbed(
            patch_size=patch_size_tuple,
            in_chans=in_channels,
            embed_dim=base_channels,
            norm_layer=nn.LayerNorm,
            spatial_dims=3,
        )

        self.pos_drop = nn.Dropout(p=drop)

        if prune_flags_list is None:
            prune_flags_list = [
                [{"prune_ln2_mlp": False, "prune_ln1_token_mixer": False},
                 {"prune_ln2_mlp": True, "prune_ln1_token_mixer": False}],
                [{"prune_ln2_mlp": False, "prune_ln1_token_mixer": False},
                 {"prune_ln2_mlp": True, "prune_ln1_token_mixer": False}],
                [{"prune_ln2_mlp": False, "prune_ln1_token_mixer": False},
                 {"prune_ln2_mlp": True, "prune_ln1_token_mixer": False}],
            ]

        self.encoder1 = EncoderStage(
            in_channels=base_channels,
            out_channels=base_channels * 2,
            num_heads=num_heads[0],
            token_mixer=token_mixer,
            num_layers=metaformer_layers[0],
            drop=drop,
            drop_path=drop_path,
            window_size=(8, 8, 8),
            prune_flags=prune_flags_list[0],
        )
        self.encoder2 = EncoderStage(
            in_channels=base_channels * 2,
            out_channels=base_channels * 4,
            num_heads=num_heads[1],
            token_mixer=token_mixer,
            num_layers=metaformer_layers[1],
            drop=drop,
            drop_path=drop_path,
            window_size=(8, 8, 8),
            prune_flags=prune_flags_list[1],
        )
        self.encoder3 = EncoderStage(
            in_channels=base_channels * 4,
            out_channels=base_channels * 8,
            num_heads=num_heads[2],
            token_mixer=token_mixer,
            num_layers=metaformer_layers[2],
            drop=drop,
            drop_path=drop_path,
            window_size=(8, 8, 8),
            prune_flags=prune_flags_list[2],
        )

        self.bottleneck = UnetrBasicBlock(
            spatial_dims=3,
            in_channels=base_channels * 8,
            out_channels=base_channels * 8,
            kernel_size=3,
            stride=1,
            norm_name="instance",
            res_block=True,
        )

        norm_name = "instance"
        self.decoder3 = UnetrUpBlock(3, base_channels * 8, base_channels * 4, 3, 2, norm_name, True)
        self.decoder2 = UnetrUpBlock(3, base_channels * 4, base_channels * 2, 3, 2, norm_name, True)
        self.decoder1 = UnetrUpBlock(3, base_channels * 2, base_channels, 3, 2, norm_name, True)

        self.seg_head = UnetOutBlock(3, base_channels, out_channels)

    def forward(self, x):
        x0 = self.patch_embed(x)
        x0 = self.pos_drop(x0)

        x1, skip1 = self.encoder1(x0)
        x2, skip2 = self.encoder2(x1)
        x3, skip3 = self.encoder3(x2)

        x3 = self.bottleneck(x3)

        d3 = self.decoder3(x3, skip3)
        d2 = self.decoder2(d3, skip2)
        d1 = self.decoder1(d2, skip1)

        seg = self.seg_head(d1)
        seg_up = F.interpolate(seg, size=x.shape[2:], mode="trilinear", align_corners=True)
        return seg_up
