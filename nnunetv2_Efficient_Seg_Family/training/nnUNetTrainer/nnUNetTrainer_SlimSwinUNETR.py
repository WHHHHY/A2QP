import torch
import torch._dynamo
from torch import nn
import torch.nn.functional as F
import numpy as np

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager

from monai.networks.nets.swin_unetr import SwinTransformer
from monai.networks.blocks import UnetrBasicBlock, UnetrUpBlock, UnetOutBlock
from monai.utils import ensure_tuple_rep

torch._dynamo.config.optimize_ddp = False


# ============================================
# ============================================
class ExplicitSwinUNETR(nn.Module):

    def __init__(
            self,
            img_size,
            in_channels,
            out_channels,
            depths=(2, 2, 2, 2),
            num_heads=(3, 6, 12, 24),
            feature_size=24,
            norm_name="instance",
            drop_rate=0.0,
            attn_drop_rate=0.0,
            dropout_path_rate=0.0,
            normalize=True,
            use_checkpoint=False,
            spatial_dims=3,
            downsample="merging",
            use_v2=False,
    ):
        super().__init__()

        img_size = ensure_tuple_rep(img_size, spatial_dims)
        patch_size = ensure_tuple_rep(2, spatial_dims)
        window_size = ensure_tuple_rep(7, spatial_dims)

        self.normalize = normalize

        self.swinViT = SwinTransformer(
            in_chans=in_channels,
            embed_dim=feature_size,
            window_size=window_size,
            patch_size=patch_size,
            depths=depths,
            num_heads=num_heads,
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=dropout_path_rate,
            norm_layer=nn.LayerNorm,
            use_checkpoint=use_checkpoint,
            spatial_dims=spatial_dims,
            downsample=downsample,
            use_v2=use_v2,
        )

        self.encoder1 = UnetrBasicBlock(
            spatial_dims=spatial_dims, in_channels=in_channels, out_channels=feature_size,
            kernel_size=3, stride=1, norm_name=norm_name, res_block=True,
        )
        self.encoder2 = UnetrBasicBlock(
            spatial_dims=spatial_dims, in_channels=feature_size, out_channels=feature_size,
            kernel_size=3, stride=1, norm_name=norm_name, res_block=True,
        )
        self.encoder3 = UnetrBasicBlock(
            spatial_dims=spatial_dims, in_channels=2 * feature_size, out_channels=2 * feature_size,
            kernel_size=3, stride=1, norm_name=norm_name, res_block=True,
        )
        self.encoder4 = UnetrBasicBlock(
            spatial_dims=spatial_dims, in_channels=4 * feature_size, out_channels=4 * feature_size,
            kernel_size=3, stride=1, norm_name=norm_name, res_block=True,
        )
        self.encoder10 = UnetrBasicBlock(
            spatial_dims=spatial_dims, in_channels=16 * feature_size, out_channels=16 * feature_size,
            kernel_size=3, stride=1, norm_name=norm_name, res_block=True,
        )

        self.decoder5 = UnetrUpBlock(
            spatial_dims=spatial_dims, in_channels=16 * feature_size, out_channels=8 * feature_size,
            kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=True,
        )
        self.decoder4 = UnetrUpBlock(
            spatial_dims=spatial_dims, in_channels=8 * feature_size, out_channels=4 * feature_size,
            kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=True,
        )
        self.decoder3 = UnetrUpBlock(
            spatial_dims=spatial_dims, in_channels=4 * feature_size, out_channels=2 * feature_size,
            kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=True,
        )
        self.decoder2 = UnetrUpBlock(
            spatial_dims=spatial_dims, in_channels=2 * feature_size, out_channels=feature_size,
            kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=True,
        )
        self.decoder1 = UnetrUpBlock(
            spatial_dims=spatial_dims, in_channels=feature_size, out_channels=feature_size,
            kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=True,
        )

        self.out = UnetOutBlock(spatial_dims=spatial_dims, in_channels=feature_size, out_channels=out_channels)

    def forward(self, x_in):
        hidden_states_out = self.swinViT(x_in, self.normalize)

        enc0 = self.encoder1(x_in)
        enc1 = self.encoder2(hidden_states_out[0])
        enc2 = self.encoder3(hidden_states_out[1])
        enc3 = self.encoder4(hidden_states_out[2])
        bottleneck = self.encoder10(hidden_states_out[4])

        dec4 = self.decoder5(bottleneck, hidden_states_out[3])
        dec3 = self.decoder4(dec4, enc3)
        dec2 = self.decoder3(dec3, enc2)
        dec1 = self.decoder2(dec2, enc1)
        out = self.decoder1(dec1, enc0)

        return self.out(out)


# ============================================
# ============================================
class SlimSwinUNETR(nn.Module):
    ""

    def __init__(
            self,
            img_size,
            in_channels,
            out_channels,
            depths=(2, 2, 2, 2),
            num_heads=(3, 6, 12, 24),
            feature_size=24,
            norm_name="instance",
            drop_rate=0.0,
            attn_drop_rate=0.0,
            dropout_path_rate=0.0,
            normalize=True,
            use_checkpoint=False,
            spatial_dims=3,
            downsample="merging",
            use_v2=False,
    ):
        super().__init__()

        img_size = ensure_tuple_rep(img_size, spatial_dims)
        patch_size = ensure_tuple_rep(2, spatial_dims)
        window_size = ensure_tuple_rep(7, spatial_dims)

        self.normalize = normalize
        self.spatial_dims = spatial_dims

        self.swinViT = SwinTransformer(
            in_chans=in_channels,
            embed_dim=feature_size,
            window_size=window_size,
            patch_size=patch_size,
            depths=depths,
            num_heads=num_heads,
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=dropout_path_rate,
            norm_layer=nn.LayerNorm,
            use_checkpoint=use_checkpoint,
            spatial_dims=spatial_dims,
            downsample=downsample,
            use_v2=use_v2,
        )

        self.encoder2 = UnetrBasicBlock(
            spatial_dims=spatial_dims, in_channels=feature_size, out_channels=feature_size,
            kernel_size=3, stride=1, norm_name=norm_name, res_block=True,
        )
        self.encoder3 = UnetrBasicBlock(
            spatial_dims=spatial_dims, in_channels=2 * feature_size, out_channels=2 * feature_size,
            kernel_size=3, stride=1, norm_name=norm_name, res_block=True,
        )
        self.encoder4 = UnetrBasicBlock(
            spatial_dims=spatial_dims, in_channels=4 * feature_size, out_channels=4 * feature_size,
            kernel_size=3, stride=1, norm_name=norm_name, res_block=True,
        )

        self.decoder5 = UnetrUpBlock(
            spatial_dims=spatial_dims, in_channels=16 * feature_size, out_channels=8 * feature_size,
            kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=True,
        )
        self.decoder4 = UnetrUpBlock(
            spatial_dims=spatial_dims, in_channels=8 * feature_size, out_channels=4 * feature_size,
            kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=True,
        )
        self.decoder3 = UnetrUpBlock(
            spatial_dims=spatial_dims, in_channels=4 * feature_size, out_channels=2 * feature_size,
            kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=True,
        )
        self.decoder2 = UnetrUpBlock(
            spatial_dims=spatial_dims, in_channels=2 * feature_size, out_channels=feature_size,
            kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=True,
        )

        if spatial_dims == 3:
            self.final_upsample = nn.Sequential(
                nn.ConvTranspose3d(feature_size, feature_size, kernel_size=2, stride=2),
                nn.InstanceNorm3d(feature_size),
                nn.LeakyReLU(inplace=True),
                nn.Conv3d(feature_size, feature_size, kernel_size=3, padding=1),
                nn.InstanceNorm3d(feature_size),
                nn.LeakyReLU(inplace=True),
            )
        else:
            self.final_upsample = nn.Sequential(
                nn.ConvTranspose2d(feature_size, feature_size, kernel_size=2, stride=2),
                nn.InstanceNorm2d(feature_size),
                nn.LeakyReLU(inplace=True),
                nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1),
                nn.InstanceNorm2d(feature_size),
                nn.LeakyReLU(inplace=True),
            )

        self.out = UnetOutBlock(spatial_dims=spatial_dims, in_channels=feature_size, out_channels=out_channels)

    def forward(self, x_in):
        # Swin Transformer: [H/2, H/4, H/8, H/16, H/32]
        hidden_states_out = self.swinViT(x_in, self.normalize)

        enc1 = self.encoder2(hidden_states_out[0])  # H/2
        enc2 = self.encoder3(hidden_states_out[1])  # H/4
        enc3 = self.encoder4(hidden_states_out[2])  # H/8

        bottleneck = hidden_states_out[4]  # H/32

        # Decoder path
        dec4 = self.decoder5(bottleneck, hidden_states_out[3])  # -> H/16
        dec3 = self.decoder4(dec4, enc3)  # -> H/8
        dec2 = self.decoder3(dec3, enc2)  # -> H/4
        dec1 = self.decoder2(dec2, enc1)  # -> H/2

        out = self.final_upsample(dec1)  # -> H/1

        return self.out(out)


# ============================================
# ============================================
class SwinUNETRPadded(nn.Module):

    def __init__(self, original_patch_size, in_channels, out_channels, feature_size=48):
        super().__init__()
        self.original_patch_size = original_patch_size
        self.padded_patch_size = [(d + 31) // 32 * 32 for d in original_patch_size]

        print(f"  [SwinUNETRPadded] Original: {original_patch_size}, Padded: {self.padded_patch_size}")

        self.swin_unetr = ExplicitSwinUNETR(
            img_size=self.padded_patch_size,
            in_channels=in_channels,
            out_channels=out_channels,
            feature_size=feature_size,
            use_checkpoint=True,
            spatial_dims=3
        )

    def forward(self, x):
        B, C, D, H, W = x.shape
        pad_d, pad_h, pad_w = self.padded_patch_size[0] - D, self.padded_patch_size[1] - H, self.padded_patch_size[
            2] - W

        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h, 0, pad_d))

        out = self.swin_unetr(x)

        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            out = out[..., :D, :H, :W]

        return out


class SlimSwinUNETRPadded(nn.Module):

    def __init__(self, original_patch_size, in_channels, out_channels, feature_size=48):
        super().__init__()
        self.original_patch_size = original_patch_size
        self.padded_patch_size = [(d + 31) // 32 * 32 for d in original_patch_size]

        print(f"  [SlimSwinUNETRPadded] Original: {original_patch_size}, Padded: {self.padded_patch_size}")

        self.swin_unetr = SlimSwinUNETR(
            img_size=self.padded_patch_size,
            in_channels=in_channels,
            out_channels=out_channels,
            feature_size=feature_size,
            use_checkpoint=True,
            spatial_dims=3
        )

    def forward(self, x):
        B, C, D, H, W = x.shape
        pad_d, pad_h, pad_w = self.padded_patch_size[0] - D, self.padded_patch_size[1] - H, self.padded_patch_size[
            2] - W

        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h, 0, pad_d))

        out = self.swin_unetr(x)

        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            out = out[..., :D, :H, :W]

        return out


# ============================================
# ============================================
class nnUNetTrainerSwinUNETR(nnUNetTrainer):

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device=device)
        self.enable_deep_supervision = False
        self.num_epochs = 2500
        self.initial_lr = 0.02
        self.compile = False

    def build_network_architecture(self, plans_manager, dataset_json, configuration_manager,
                                   num_input_channels, num_segmentation_heads, enable_deep_supervision=True):
        cfg = self._get_configuration(plans_manager, configuration_manager)
        patch_size = self._get_patch_size(cfg)
        feature_size = 48

        print(f"[nnUNetTrainerSwinUNETR] Building SwinUNETR")
        print(f"  in_channels: {num_input_channels}, out_channels: {num_segmentation_heads}")
        print(f"  feature_size: {feature_size}, patch_size: {patch_size}")

        return SwinUNETRPadded(
            original_patch_size=patch_size,
            in_channels=num_input_channels,
            out_channels=num_segmentation_heads,
            feature_size=feature_size
        )

    def _get_configuration(self, plans_manager, configuration_manager):
        if hasattr(self, 'configuration_manager') and self.configuration_manager is not None:
            cfg = self.configuration_manager
        else:
            cfg = configuration_manager
        if isinstance(cfg, list): cfg = cfg[0]
        if isinstance(cfg, str): cfg = plans_manager.get_configuration(cfg)
        return cfg

    def _get_patch_size(self, cfg):
        if hasattr(cfg, 'patch_size'):
            return cfg.patch_size
        elif hasattr(cfg, 'configuration') and isinstance(cfg.configuration, dict):
            return cfg.configuration.get('patch_size', [96, 96, 96])
        return [96, 96, 96]

    def set_deep_supervision_enabled(self, enabled: bool):
        pass


# ============================================
# nnUNet Trainer: SlimSwinUNETR
# ============================================
class nnUNetTrainer_SlimSwinUNETR(nnUNetTrainer):
    ""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device=device)
        self.enable_deep_supervision = False
        self.num_epochs = 2500
        self.initial_lr = 0.02
        self.compile = False

    def build_network_architecture(self, plans_manager, dataset_json, configuration_manager,
                                   num_input_channels, num_segmentation_heads, enable_deep_supervision=True):
        cfg = self._get_configuration(plans_manager, configuration_manager)
        patch_size = self._get_patch_size(cfg)
        feature_size = 48

        print(f"[nnUNetTrainerSlimSwinUNETR] Building SlimSwinUNETR")
        print(f"  in_channels: {num_input_channels}, out_channels: {num_segmentation_heads}")
        print(f"  feature_size: {feature_size}, patch_size: {patch_size}")

        return SlimSwinUNETRPadded(
            original_patch_size=patch_size,
            in_channels=num_input_channels,
            out_channels=num_segmentation_heads,
            feature_size=feature_size
        )

    def _get_configuration(self, plans_manager, configuration_manager):
        if hasattr(self, 'configuration_manager') and self.configuration_manager is not None:
            cfg = self.configuration_manager
        else:
            cfg = configuration_manager
        if isinstance(cfg, list): cfg = cfg[0]
        if isinstance(cfg, str): cfg = plans_manager.get_configuration(cfg)
        return cfg

    def _get_patch_size(self, cfg):
        if hasattr(cfg, 'patch_size'):
            return cfg.patch_size
        elif hasattr(cfg, 'configuration') and isinstance(cfg.configuration, dict):
            return cfg.configuration.get('patch_size', [96, 96, 96])
        return [96, 96, 96]

    def set_deep_supervision_enabled(self, enabled: bool):
        pass


# ============================================
# ============================================
def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def format_number(num):
    if num >= 1e9: return f"{num / 1e9:.2f}B"
    if num >= 1e6: return f"{num / 1e6:.2f}M"
    if num >= 1e3: return f"{num / 1e3:.2f}K"
    return str(num)


def compare_models(patch_size=[48, 192, 192], in_channels=1, out_channels=14, feature_size=48):

    print("=" * 70)
    print("SwinUNETR vs SlimSwinUNETR 对比")
    print("=" * 70)
    print(f"配置: patch={patch_size}, in_ch={in_channels}, out_ch={out_channels}, fs={feature_size}")
    print()

    model_orig = SwinUNETRPadded(patch_size, in_channels, out_channels, feature_size)
    model_slim = SlimSwinUNETRPadded(patch_size, in_channels, out_channels, feature_size)

    total_orig, _ = count_parameters(model_orig)
    total_slim, _ = count_parameters(model_slim)

    print("\n【参数量对比】")
    print("-" * 50)
    print(f"{'SwinUNETR (原始)':<30} {format_number(total_orig):>15}")
    print(f"{'SlimSwinUNETR (精简)':<30} {format_number(total_slim):>15}")
    print("-" * 50)
    reduction = (total_orig - total_slim) / total_orig * 100
    print(f"减少: {format_number(total_orig - total_slim)} ({reduction:.2f}%)")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model_orig.eval().to(device)
    model_slim.eval().to(device)

    with torch.no_grad():
        x = torch.randn(1, in_channels, *patch_size).to(device)
        out_orig = model_orig(x)
        out_slim = model_slim(x)

    print("\n【输出验证】")
    print(f"输入: {tuple(x.shape)}")
    print(f"SwinUNETR 输出: {tuple(out_orig.shape)}")
    print(f"SlimSwinUNETR 输出: {tuple(out_slim.shape)}")
    print(f"形状一致: {out_orig.shape == out_slim.shape}")

    try:
        from fvcore.nn import FlopCountAnalysis
        model_orig.swin_unetr.swinViT.use_checkpoint = False
        model_slim.swin_unetr.swinViT.use_checkpoint = False

        flops_orig = FlopCountAnalysis(model_orig.cpu(), torch.randn(1, in_channels, *patch_size)).total()
        flops_slim = FlopCountAnalysis(model_slim.cpu(), torch.randn(1, in_channels, *patch_size)).total()

        print("\n【FLOPs对比】")
        print(f"SwinUNETR: {format_number(flops_orig)}")
        print(f"SlimSwinUNETR: {format_number(flops_slim)}")
        print(f"减少: {format_number(flops_orig - flops_slim)} ({(flops_orig - flops_slim) / flops_orig * 100:.2f}%)")
    except ImportError:
        print("\n提示: 安装 fvcore 可计算 FLOPs: pip install fvcore")

    print("\n" + "=" * 70)
    return model_orig, model_slim


# ============================================
# ============================================
if __name__ == "__main__":
    compare_models()

    print("\n【nnUNetv2 使用方法】")
    print("-" * 70)
    print("1. 将此文件保存到 nnunetv2/training/nnUNetTrainer/ 目录下")
    print("2. 训练原始 SwinUNETR:")
    print("   nnUNetv2_train DATASET_ID 3d_fullres FOLD -tr nnUNetTrainerSwinUNETR")
    print("3. 训练 SlimSwinUNETR:")
    print("   nnUNetv2_train DATASET_ID 3d_fullres FOLD -tr nnUNetTrainerSlimSwinUNETR")
    print("-" * 70)
