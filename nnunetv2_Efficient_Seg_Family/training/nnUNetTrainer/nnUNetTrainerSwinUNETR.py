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

        # --- 1. Backbone: Swin Transformer ---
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

        # --- 2. Encoders (Skip Connection Projections) ---
        self.encoder1 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=True,
        )

        self.encoder2 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=feature_size,
            out_channels=feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=True,
        )

        self.encoder3 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=2 * feature_size,
            out_channels=2 * feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=True,
        )

        self.encoder4 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=4 * feature_size,
            out_channels=4 * feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=True,
        )

        self.encoder10 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=16 * feature_size,
            out_channels=16 * feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=True,
        )

        # --- 3. Decoders (Upsampling path) ---
        self.decoder5 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=16 * feature_size,
            out_channels=8 * feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=True,
        )

        self.decoder4 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=feature_size * 8,
            out_channels=feature_size * 4,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=True,
        )

        self.decoder3 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=feature_size * 4,
            out_channels=feature_size * 2,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=True,
        )

        self.decoder2 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=feature_size * 2,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=True,
        )

        self.decoder1 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=feature_size,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=True,
        )

        self.out = UnetOutBlock(
            spatial_dims=spatial_dims,
            in_channels=feature_size,
            out_channels=out_channels
        )

    def forward(self, x_in):
        hidden_states_out = self.swinViT(x_in, self.normalize)

        enc0 = self.encoder1(x_in)

        # Level 1 (H/2)
        enc1 = self.encoder2(hidden_states_out[0])

        # Level 2 (H/4)
        enc2 = self.encoder3(hidden_states_out[1])

        # Level 3 (H/8)
        enc3 = self.encoder4(hidden_states_out[2])


        # Level 5 (H/32): Bottleneck
        bottleneck = self.encoder10(hidden_states_out[4])

        dec4 = self.decoder5(bottleneck, hidden_states_out[3])

        dec3 = self.decoder4(dec4, enc3)

        dec2 = self.decoder3(dec3, enc2)

        dec1 = self.decoder2(dec2, enc1)

        out = self.decoder1(dec1, enc0)

        logits = self.out(out)
        return logits


class SwinUNETRPadded(nn.Module):
    ""

    def __init__(self, original_patch_size, in_channels, out_channels, feature_size=48):
        super().__init__()
        self.original_patch_size = original_patch_size

        self.padded_patch_size = [
            (d + 31) // 32 * 32 for d in original_patch_size
        ]

        print(f"  [SwinUNETRPadded] Original patch size: {original_patch_size}")
        print(f"  [SwinUNETRPadded] Padded network input size: {self.padded_patch_size}")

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
        pad_d = self.padded_patch_size[0] - D
        pad_h = self.padded_patch_size[1] - H
        pad_w = self.padded_patch_size[2] - W

        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h, 0, pad_d))

        out = self.swin_unetr(x)

        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            out = out[..., :D, :H, :W]

        return out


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

        if hasattr(self, 'configuration_manager') and self.configuration_manager is not None:
            cfg = self.configuration_manager
        else:
            cfg = configuration_manager

        if isinstance(cfg, list): cfg = cfg[0]
        if isinstance(cfg, str): cfg = plans_manager.get_configuration(cfg)

        if hasattr(cfg, 'patch_size'):
            patch_size = cfg.patch_size
        elif hasattr(cfg, 'configuration') and isinstance(cfg.configuration, dict):
            patch_size = cfg.configuration.get('patch_size')
        else:
            # Fallback
            patch_size = [96, 96, 96]

        feature_size = 48
        feature_src = "default"
        runtime_hints = getattr(self, "_codex_runtime_hints", {}) or {}
        if isinstance(runtime_hints, dict):
            hinted = runtime_hints.get("swin_feature_size", None)
            if hinted is not None:
                try:
                    hinted = int(hinted)
                    if hinted > 0:
                        feature_size = hinted
                        feature_src = "runtime hint"
                except Exception:
                    pass

        print(f"Building SwinUNETR Wrapper with:")
        print(f" - in_channels: {num_input_channels}")
        print(f" - out_channels: {num_segmentation_heads}")
        print(f" - target feature_size: {feature_size} ({feature_src})")
        print(f" - detected patch_size: {patch_size}")

        network = SwinUNETRPadded(
            original_patch_size=patch_size,
            in_channels=num_input_channels,
            out_channels=num_segmentation_heads,
            feature_size=feature_size
        )

        # weights_path = "path/to/swin_unetr.base_5000ep_f48_lr2e-4_pretrained.pt"
        # if os.path.exists(weights_path):
        #     state_dict = torch.load(weights_path)
        #     # network.swin_unetr.load_from(state_dict)

        return network

    def set_deep_supervision_enabled(self, enabled: bool):
        pass

import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


# ----------------------------
# ----------------------------
@torch.no_grad()
def linear_cka(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    ""
    X = X.float()
    Y = Y.float()
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)

    XtY = X.T @ Y
    XtX = X.T @ X
    YtY = Y.T @ Y

    num = torch.linalg.norm(XtY, ord="fro") ** 2
    den = torch.linalg.norm(XtX, ord="fro") * torch.linalg.norm(YtY, ord="fro")
    return num / (den + eps)


# ----------------------------
# ----------------------------
def extract_tensors(obj: Any) -> List[torch.Tensor]:
    ts: List[torch.Tensor] = []
    if torch.is_tensor(obj):
        ts.append(obj)
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            ts.extend(extract_tensors(x))
    elif isinstance(obj, dict):
        for v in obj.values():
            ts.extend(extract_tensors(v))
    return ts


# ----------------------------
# ----------------------------
def _is_blc(t: torch.Tensor) -> bool:
    ""
    if t.dim() != 3:
        return False
    B, d1, d2 = t.shape
    return (d2 <= 2048) and (d1 > d2)


def adaptive_max_pool_to(t: torch.Tensor, target_spatial: Tuple[int, ...]) -> torch.Tensor:
    ""
    if t.dim() == 5:
        if t.shape[2:] == target_spatial:
            return t
        return F.adaptive_max_pool3d(t, output_size=target_spatial)
    if t.dim() == 4:
        if t.shape[2:] == target_spatial:
            return t
        return F.adaptive_max_pool2d(t, output_size=target_spatial)
    if t.dim() == 3:
        if len(target_spatial) != 1:
            return t
        L = target_spatial[0]
        if _is_blc(t):
            # (B, L, C) -> (B, C, L) pool -> back
            t2 = t.permute(0, 2, 1)
            t2 = F.adaptive_max_pool1d(t2, output_size=L)
            return t2.permute(0, 2, 1)
        else:
            # (B, C, L)
            return F.adaptive_max_pool1d(t, output_size=L)
    return t


def common_target_spatial(tensors: List[torch.Tensor]) -> Optional[Tuple[int, ...]]:
    ""
    if not tensors:
        return None

    def spatial_shape(t: torch.Tensor) -> Optional[Tuple[int, ...]]:
        if t.dim() in (4, 5):
            return tuple(t.shape[2:])
        if t.dim() == 3:
            if _is_blc(t):
                return (t.shape[1],)  # L
            else:
                return (t.shape[2],)  # L
        if t.dim() == 2:
            return tuple()  # no spatial
        return None

    shapes = [spatial_shape(t) for t in tensors]
    if any(s is None for s in shapes):
        return None
    ndims = {len(s) for s in shapes}
    if len(ndims) != 1:
        return None

    min_shape = []
    for k in range(len(shapes[0])):
        min_shape.append(min(s[k] for s in shapes))
    return tuple(min_shape)


# ----------------------------
# ----------------------------
def to_2d_samples(t: torch.Tensor) -> torch.Tensor:
    ""
    if t.dim() == 5 or t.dim() == 4:
        # (B, C, *S) -> (B, *S, C) -> (N, C)
        B, C = t.shape[0], t.shape[1]
        t_perm = t.permute(0, *range(2, t.dim()), 1).contiguous()
        return t_perm.view(-1, C)

    if t.dim() == 3:
        if _is_blc(t):
            # (B, L, C)
            return t.contiguous().view(-1, t.shape[-1])
        else:
            # (B, C, L) -> (B, L, C)
            t2 = t.permute(0, 2, 1).contiguous()
            return t2.view(-1, t2.shape[-1])

    if t.dim() == 2:
        return t.contiguous()

    return t.reshape(-1, 1).contiguous()


def maybe_subsample_rows(X: torch.Tensor, Y: torch.Tensor, max_samples: int) -> Tuple[torch.Tensor, torch.Tensor]:
    ""
    N = min(X.shape[0], Y.shape[0])
    X = X[:N]
    Y = Y[:N]
    if N > max_samples:
        idx = torch.randperm(N, device=X.device)[:max_samples]
        X = X[idx]
        Y = Y[idx]
    return X, Y


# ----------------------------
# ----------------------------
@dataclass
class LayerCKARecord:
    step: int
    name: str
    module_type: str
    in_shape: Tuple[int, ...]
    out_shape: Tuple[int, ...]
    cka: float


class LayerIOCKA:
    ""
    def __init__(
        self,
        model: nn.Module,
        *,
        device: Optional[torch.device] = None,
        leaf_only: bool = True,
        name_allowlist: Optional[List[str]] = None,
        max_samples: int = 20000,
        verbose_skip: bool = False,
    ):
        self.model = model
        self.device = device
        self.leaf_only = leaf_only
        self.name_allowset = set(name_allowlist) if name_allowlist is not None else None
        self.max_samples = max_samples
        self.verbose_skip = verbose_skip

        self._handles: List[Any] = []
        self._step = 0
        self.records: List[LayerCKARecord] = []

    def _should_hook(self, name: str, m: nn.Module) -> bool:
        if name == "":
            return False
        if self.name_allowset is not None:
            return name in self.name_allowset
        if self.leaf_only:
            return len(list(m.children())) == 0
        return True

    def _hook_fn(self, name: str, m: nn.Module):
        def hook(module: nn.Module, inputs: Tuple[Any, ...], output: Any):
            self._step += 1

            in_ts = extract_tensors(inputs)
            out_ts = extract_tensors(output)

            if len(in_ts) == 0 or len(out_ts) == 0:
                if self.verbose_skip:
                    print(f"[SKIP] {name} (no tensor in/out)")
                return

            for oi, out_t in enumerate(out_ts):
                all_for_target = in_ts + [out_t]
                tgt = common_target_spatial(all_for_target)

                pooled_ins = []
                for t in in_ts:
                    tt = t
                    if tgt is not None and len(tgt) > 0:
                        tt = adaptive_max_pool_to(tt, tgt)
                    pooled_ins.append(tt)

                if len(pooled_ins) == 1:
                    in_repr = pooled_ins[0]
                else:
                    try:
                        if pooled_ins[0].dim() in (4, 5):
                            in_repr = torch.cat(pooled_ins, dim=1)
                        elif pooled_ins[0].dim() == 3 and not _is_blc(pooled_ins[0]):
                            # (B, C, L)
                            in_repr = torch.cat(pooled_ins, dim=1)
                        elif pooled_ins[0].dim() == 3 and _is_blc(pooled_ins[0]):
                            # (B, L, C)
                            in_repr = torch.cat(pooled_ins, dim=2)
                        else:
                            in_repr = pooled_ins[0]
                    except Exception:
                        in_repr = pooled_ins[0]

                out_repr = out_t
                if tgt is not None and len(tgt) > 0:
                    out_repr = adaptive_max_pool_to(out_repr, tgt)

                X = to_2d_samples(in_repr)
                Y = to_2d_samples(out_repr)

                X, Y = maybe_subsample_rows(X, Y, self.max_samples)

                if X.shape[0] < 2:
                    if self.verbose_skip:
                        print(f"[SKIP] {name} (too few samples after flatten)")
                    continue

                cka_val = linear_cka(X, Y).item()

                out_name = name if len(out_ts) == 1 else f"{name}::out{oi}"
                self.records.append(
                    LayerCKARecord(
                        step=self._step,
                        name=out_name,
                        module_type=module.__class__.__name__,
                        in_shape=tuple(in_repr.shape),
                        out_shape=tuple(out_repr.shape),
                        cka=cka_val,
                    )
                )
        return hook

    def register(self):
        self.remove()
        for name, m in self.model.named_modules():
            if self._should_hook(name, m):
                h = m.register_forward_hook(self._hook_fn(name, m))
                self._handles.append(h)
        return self

    def remove(self):
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles = []

    @torch.no_grad()
    def run(self, x: torch.Tensor, *, autocast: bool = False):
        self.records = []
        self._step = 0

        if self.device is not None:
            self.model.to(self.device)
            x = x.to(self.device)

        self.model.eval()

        if autocast and x.is_cuda:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                _ = self.model(x)
        else:
            _ = self.model(x)

        self.records.sort(key=lambda r: r.step)
        return self.records


# ----------------------------
# ----------------------------
if __name__ == "__main__":
    patch_size = [96, 96, 96]
    in_channels = 1
    out_channels = 14

    model = SwinUNETRPadded(
        original_patch_size=patch_size,
        in_channels=in_channels,
        out_channels=out_channels,
        feature_size=48,
    )

    x = torch.randn(1, in_channels, *patch_size)

    tracker = LayerIOCKA(
        model,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        leaf_only=True,
        max_samples=20000,
    ).register()

    records = tracker.run(x)
    tracker.remove()

    print("\n===== Layer IO CKA (leaf modules) =====")
    for r in records:
        print(f"[{r.step:04d}] {r.name:60s} ({r.module_type:18s}) "
              f"in={r.in_shape} out={r.out_shape}  CKA={r.cka:.6f}")

    allow = [
        "swin_unetr.swinViT",
        "swin_unetr.encoder1",
        "swin_unetr.encoder2",
        "swin_unetr.encoder3",
        "swin_unetr.encoder4",
        "swin_unetr.encoder10",
        "swin_unetr.decoder5",
        "swin_unetr.decoder4",
        "swin_unetr.decoder3",
        "swin_unetr.decoder2",
        "swin_unetr.decoder1",
        "swin_unetr.out",
    ]
    tracker2 = LayerIOCKA(
        model,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        leaf_only=False,
        name_allowlist=allow,
        max_samples=50000,
    ).register()

    records2 = tracker2.run(x)
    tracker2.remove()

    print("\n===== Layer IO CKA (forward-level modules) =====")
    for r in records2:
        print(f"[{r.step:04d}] {r.name:30s} ({r.module_type:18s}) "
              f"in={r.in_shape} out={r.out_shape}  CKA={r.cka:.6f}")
