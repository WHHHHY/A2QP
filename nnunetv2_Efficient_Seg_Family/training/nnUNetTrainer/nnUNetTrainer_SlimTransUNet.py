import torch
import torch.nn as nn
import numpy as np
from copy import deepcopy
from typing import Union, List, Tuple
import time
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

# ============================================================================
# ============================================================================

class InitWeights_He:
    def __init__(self, neg_slope=1e-2):
        self.neg_slope = neg_slope

    def __call__(self, module):
        if isinstance(module, (nn.Conv3d, nn.Conv2d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
            module.weight = nn.init.kaiming_normal_(module.weight, a=self.neg_slope)
            if module.bias is not None:
                module.bias = nn.init.constant_(module.bias, 0)


class ConvDropoutNormNonlin(nn.Module):
    def __init__(self, input_channels, output_channels,
                 conv_op=nn.Conv2d, conv_kwargs=None,
                 norm_op=nn.BatchNorm2d, norm_op_kwargs=None,
                 dropout_op=nn.Dropout2d, dropout_op_kwargs=None,
                 nonlin=nn.LeakyReLU, nonlin_kwargs=None):
        super().__init__()
        if nonlin_kwargs is None:
            nonlin_kwargs = {'negative_slope': 1e-2, 'inplace': True}
        if dropout_op_kwargs is None:
            dropout_op_kwargs = {'p': 0.5, 'inplace': True}
        if norm_op_kwargs is None:
            norm_op_kwargs = {'eps': 1e-5, 'affine': True, 'momentum': 0.1}
        if conv_kwargs is None:
            conv_kwargs = {'kernel_size': 3, 'stride': 1, 'padding': 1, 'dilation': 1, 'bias': True}

        self.conv = conv_op(input_channels, output_channels, **conv_kwargs)
        if dropout_op is not None and dropout_op_kwargs['p'] is not None and dropout_op_kwargs['p'] > 0:
            self.dropout = dropout_op(**dropout_op_kwargs)
        else:
            self.dropout = None
        self.instnorm = norm_op(output_channels, **norm_op_kwargs)
        self.lrelu = nonlin(**nonlin_kwargs)

    def forward(self, x):
        x = self.conv(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return self.lrelu(self.instnorm(x))


class StackedConvLayers(nn.Module):
    def __init__(self, input_feature_channels, output_feature_channels, num_convs,
                 conv_op=nn.Conv2d, conv_kwargs=None,
                 norm_op=nn.BatchNorm2d, norm_op_kwargs=None,
                 dropout_op=nn.Dropout2d, dropout_op_kwargs=None,
                 nonlin=nn.LeakyReLU, nonlin_kwargs=None, first_stride=None,
                 basic_block=ConvDropoutNormNonlin):
        super().__init__()
        self.output_channels = output_feature_channels
        self.conv_kwargs = deepcopy(conv_kwargs) if conv_kwargs is not None else {}

        if first_stride is not None:
            self.conv_kwargs_first_conv = deepcopy(self.conv_kwargs)
            self.conv_kwargs_first_conv['stride'] = first_stride
        else:
            self.conv_kwargs_first_conv = self.conv_kwargs

        self.blocks = nn.Sequential(
            *([basic_block(input_feature_channels, output_feature_channels, conv_op,
                           self.conv_kwargs_first_conv,
                           norm_op, norm_op_kwargs, dropout_op, dropout_op_kwargs,
                           nonlin, nonlin_kwargs)] +
              [basic_block(output_feature_channels, output_feature_channels, conv_op,
                           self.conv_kwargs,
                           norm_op, norm_op_kwargs, dropout_op, dropout_op_kwargs,
                           nonlin, nonlin_kwargs) for _ in range(num_convs - 1)]))

    def forward(self, x):
        return self.blocks(x)


class Upsample(nn.Module):
    def __init__(self, size=None, scale_factor=None, mode='nearest', align_corners=False):
        super().__init__()
        self.align_corners = align_corners
        self.mode = mode
        self.scale_factor = scale_factor
        self.size = size

    def forward(self, x):
        return nn.functional.interpolate(x, size=self.size, scale_factor=self.scale_factor,
                                         mode=self.mode, align_corners=self.align_corners)


# ============================================================================
# ============================================================================

class Attention(nn.Module):
    """Multi-Head Self-Attention"""
    def __init__(self, hidden_size, num_heads, attention_dropout_rate=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5

        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.out = nn.Linear(hidden_size, hidden_size)
        self.attn_dropout = nn.Dropout(attention_dropout_rate)
        self.proj_dropout = nn.Dropout(attention_dropout_rate)

    def forward(self, x):
        B, N, C = x.shape
        q = self.query(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.key(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.value(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_dropout(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.out(x)
        x = self.proj_dropout(x)
        return x


class MLP(nn.Module):
    """Feed-Forward Network"""
    def __init__(self, hidden_size, mlp_dim, dropout_rate=0.1):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, hidden_size)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_dim, dropout_rate=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads, dropout_rate)
        self.norm2 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.mlp = MLP(hidden_size, mlp_dim, dropout_rate)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class SlimTransformer3D(nn.Module):
    ""
    def __init__(self, feat_channels, feat_size, hidden_size=768, num_layers=6,
                 num_heads=12, mlp_dim=3072, dropout_rate=0.1):
        super().__init__()
        self.feat_size = feat_size  # [D, H, W]
        self.hidden_size = hidden_size
        self.num_patches = feat_size[0] * feat_size[1] * feat_size[2]

        self.patch_embedding = nn.Linear(feat_channels, hidden_size)

        self.position_embeddings = nn.Parameter(torch.zeros(1, self.num_patches, hidden_size))
        self.dropout = nn.Dropout(dropout_rate)

        self.blocks = nn.ModuleList([
            TransformerBlock(hidden_size, num_heads, mlp_dim, dropout_rate)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(hidden_size, eps=1e-6)

    def forward(self, x):
        B, C, D, H, W = x.shape

        # (B, C, D, H, W) -> (B, D*H*W, C)
        x = x.permute(0, 2, 3, 4, 1).reshape(B, -1, C)

        # Patch Embedding
        x = self.patch_embedding(x)
        x = x + self.position_embeddings
        x = self.dropout(x)

        # Transformer Blocks
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)

        # (B, D*H*W, hidden_size) -> (B, hidden_size, D, H, W)
        x = x.permute(0, 2, 1).reshape(B, self.hidden_size, D, H, W)
        return x


# ============================================================================
# ============================================================================

class SlimTransUNet3D(nn.Module):
    ""
    def __init__(self, input_channels, base_num_features, num_classes, num_pool,
                 num_conv_per_stage=2, feat_map_mul_on_downscale=2,
                 conv_op=nn.Conv3d, norm_op=nn.InstanceNorm3d, norm_op_kwargs=None,
                 dropout_op=nn.Dropout3d, dropout_op_kwargs=None,
                 nonlin=nn.LeakyReLU, nonlin_kwargs=None,
                 deep_supervision=False,
                 weightInitializer=InitWeights_He(1e-2),
                 pool_op_kernel_sizes=None, conv_kernel_sizes=None,
                 convolutional_pooling=True, convolutional_upsampling=True,
                 max_num_features=None, basic_block=ConvDropoutNormNonlin,
                 seg_output_use_bias=False, patch_size=None,
                 vit_depth=6, vit_hidden_size=768, vit_mlp_dim=3072, vit_num_heads=12):

        super().__init__()

        self.do_ds = deep_supervision
        self.conv_op = conv_op
        self.num_classes = num_classes

        if nonlin_kwargs is None:
            nonlin_kwargs = {'negative_slope': 1e-2, 'inplace': True}
        if dropout_op_kwargs is None:
            dropout_op_kwargs = {'p': 0.0, 'inplace': True}
        if norm_op_kwargs is None:
            norm_op_kwargs = {'eps': 1e-5, 'affine': True}

        self.conv_kwargs = {'stride': 1, 'dilation': 1, 'bias': True}
        self.nonlin = nonlin
        self.nonlin_kwargs = nonlin_kwargs
        self.dropout_op_kwargs = dropout_op_kwargs
        self.norm_op_kwargs = norm_op_kwargs
        self.norm_op = norm_op
        self.dropout_op = dropout_op
        self.weightInitializer = weightInitializer

        if conv_op == nn.Conv3d:
            upsample_mode = 'trilinear'
            transpconv = nn.ConvTranspose3d
        else:
            raise ValueError("Only support 3D")

        # ═══════════════════════════════════════════════════════════════════
        # ═══════════════════════════════════════════════════════════════════

        self.original_pool_op_kernel_sizes = pool_op_kernel_sizes
        self.original_conv_kernel_sizes = conv_kernel_sizes

        self.pool_op_kernel_sizes = pool_op_kernel_sizes[1:]
        self.conv_kernel_sizes = conv_kernel_sizes[1:]

        self.num_pool = num_pool - 1

        self.conv_pad_sizes = []
        for krnl in self.conv_kernel_sizes:
            self.conv_pad_sizes.append([1 if i == 3 else 0 for i in krnl])

        self.max_num_features = max_num_features if max_num_features else 320

        # ═══════════════════════════════════════════════════════════════════
        # ═══════════════════════════════════════════════════════════════════
        first_pool_kernel = pool_op_kernel_sizes[0]
        first_conv_kernel = conv_kernel_sizes[0]
        first_padding = [1 if k == 3 else 0 for k in first_conv_kernel]

        self.initial_conv = nn.Sequential(
            conv_op(input_channels, base_num_features,
                    kernel_size=first_conv_kernel, stride=first_pool_kernel,
                    padding=first_padding, bias=True),
            norm_op(base_num_features, **norm_op_kwargs),
            nonlin(**nonlin_kwargs)
        )

        # ═══════════════════════════════════════════════════════════════════
        # ═══════════════════════════════════════════════════════════════════
        self.conv_blocks_context = nn.ModuleList()
        self.td = nn.ModuleList()

        output_features = base_num_features
        input_features = base_num_features

        for d in range(self.num_pool):
            if d != 0 and convolutional_pooling:
                first_stride = self.pool_op_kernel_sizes[d - 1]
            else:
                first_stride = None

            self.conv_kwargs['kernel_size'] = self.conv_kernel_sizes[d]
            self.conv_kwargs['padding'] = self.conv_pad_sizes[d]

            self.conv_blocks_context.append(
                StackedConvLayers(input_features, output_features, num_conv_per_stage,
                                  self.conv_op, self.conv_kwargs, self.norm_op,
                                  self.norm_op_kwargs, self.dropout_op,
                                  self.dropout_op_kwargs, self.nonlin, self.nonlin_kwargs,
                                  first_stride, basic_block=basic_block)
            )
            input_features = output_features
            output_features = int(np.round(output_features * feat_map_mul_on_downscale))
            output_features = min(output_features, self.max_num_features)

        # ═══════════════════════════════════════════════════════════════════
        #  Bottleneck
        # ═══════════════════════════════════════════════════════════════════
        if convolutional_pooling:
            first_stride = self.pool_op_kernel_sizes[-1]
        else:
            first_stride = None

        final_num_features = output_features

        self.conv_kwargs['kernel_size'] = self.conv_kernel_sizes[-1]
        self.conv_kwargs['padding'] = self.conv_pad_sizes[-1]

        self.conv_blocks_context.append(nn.Sequential(
            StackedConvLayers(input_features, output_features, num_conv_per_stage - 1,
                              self.conv_op, self.conv_kwargs, self.norm_op,
                              self.norm_op_kwargs, self.dropout_op, self.dropout_op_kwargs,
                              self.nonlin, self.nonlin_kwargs, first_stride, basic_block=basic_block),
            StackedConvLayers(output_features, final_num_features, 1,
                              self.conv_op, self.conv_kwargs, self.norm_op,
                              self.norm_op_kwargs, self.dropout_op, self.dropout_op_kwargs,
                              self.nonlin, self.nonlin_kwargs, basic_block=basic_block)
        ))

        # ═══════════════════════════════════════════════════════════════════
        # ═══════════════════════════════════════════════════════════════════
        self.patch_size = patch_size
        if self.patch_size is not None:
            down_factors = np.array(pool_op_kernel_sizes[0], dtype=int)
            for k in self.pool_op_kernel_sizes:
                down_factors = down_factors * np.array(k)

            feat_size = [int(patch_size[i] / down_factors[i]) for i in range(3)]
            print(f"[SlimTransUNet] Patch={patch_size}, TotalDownScale={down_factors}, ViT FeatSize={feat_size}")
            print(f"[SlimTransUNet] ViT Depth={vit_depth} (reduced from 12)")
            print(f"[SlimTransUNet] Encoder/Decoder layers={self.num_pool} (reduced by 1)")

            self.transformer = SlimTransformer3D(
                feat_channels=final_num_features,
                feat_size=feat_size,
                hidden_size=vit_hidden_size,
                num_layers=vit_depth,
                num_heads=vit_num_heads,
                mlp_dim=vit_mlp_dim
            )
            self.conv_more = nn.Conv3d(vit_hidden_size, final_num_features, 1)
        else:
            raise ValueError("SlimTransUNet requires 'patch_size'")

        # ═══════════════════════════════════════════════════════════════════
        # ═══════════════════════════════════════════════════════════════════
        self.tu = nn.ModuleList()
        self.conv_blocks_localization = nn.ModuleList()
        self.seg_outputs = nn.ModuleList()

        for u in range(self.num_pool):
            nfeatures_from_down = final_num_features
            nfeatures_from_skip = self.conv_blocks_context[-(2 + u)].output_channels
            n_features_after_tu_and_concat = nfeatures_from_skip * 2

            if u != self.num_pool - 1 and not convolutional_upsampling:
                final_num_features = self.conv_blocks_context[-(3 + u)].output_channels
            else:
                final_num_features = nfeatures_from_skip

            if not convolutional_upsampling:
                self.tu.append(Upsample(scale_factor=self.pool_op_kernel_sizes[-(u + 1)], mode=upsample_mode))
            else:
                self.tu.append(transpconv(nfeatures_from_down, nfeatures_from_skip,
                                          self.pool_op_kernel_sizes[-(u + 1)],
                                          self.pool_op_kernel_sizes[-(u + 1)], bias=False))

            self.conv_kwargs['kernel_size'] = self.conv_kernel_sizes[-(u + 1)]
            self.conv_kwargs['padding'] = self.conv_pad_sizes[-(u + 1)]

            self.conv_blocks_localization.append(nn.Sequential(
                StackedConvLayers(n_features_after_tu_and_concat, nfeatures_from_skip,
                                  num_conv_per_stage - 1, self.conv_op, self.conv_kwargs,
                                  self.norm_op, self.norm_op_kwargs, self.dropout_op,
                                  self.dropout_op_kwargs, self.nonlin, self.nonlin_kwargs,
                                  basic_block=basic_block),
                StackedConvLayers(nfeatures_from_skip, final_num_features, 1,
                                  self.conv_op, self.conv_kwargs, self.norm_op,
                                  self.norm_op_kwargs, self.dropout_op, self.dropout_op_kwargs,
                                  self.nonlin, self.nonlin_kwargs, basic_block=basic_block)
            ))

        # ═══════════════════════════════════════════════════════════════════
        # ═══════════════════════════════════════════════════════════════════
        self.final_upsample = nn.ConvTranspose3d(
            final_num_features, final_num_features,
            kernel_size=pool_op_kernel_sizes[0],
            stride=pool_op_kernel_sizes[0],
            bias=False
        )
        self.final_conv = nn.Sequential(
            conv_op(final_num_features, final_num_features, kernel_size=3, padding=1, bias=True),
            norm_op(final_num_features, **norm_op_kwargs),
            nonlin(**nonlin_kwargs)
        )

        # Segmentation Heads
        for ds in range(len(self.conv_blocks_localization)):
            self.seg_outputs.append(
                conv_op(self.conv_blocks_localization[ds][-1].output_channels,
                        num_classes, 1, 1, 0, 1, 1, seg_output_use_bias)
            )
        self.final_seg = conv_op(final_num_features, num_classes, 1, 1, 0, 1, 1, seg_output_use_bias)

        if self.weightInitializer is not None:
            self.apply(self.weightInitializer)

    def forward(self, x):
        skips = []
        seg_outputs = []

        x = self.initial_conv(x)

        # Encoder
        for d in range(len(self.conv_blocks_context) - 1):
            x = self.conv_blocks_context[d](x)
            skips.append(x)

        # Bottleneck
        x = self.conv_blocks_context[-1](x)

        # Slim Transformer
        x = self.transformer(x)
        x = self.conv_more(x)

        # Decoder
        for u in range(len(self.tu)):
            x = self.tu[u](x)
            x = torch.cat((x, skips[-(u + 1)]), dim=1)
            x = self.conv_blocks_localization[u](x)
            if self.do_ds:
                seg_outputs.append(self.seg_outputs[u](x))

        x = self.final_upsample(x)
        x = self.final_conv(x)

        if self.do_ds:
            seg_outputs.append(self.final_seg(x))
            return seg_outputs[::-1]
        else:
            return self.final_seg(x)


# ============================================================================
# ============================================================================

class nnUNetTrainer_SlimTransUNet(nnUNetTrainer):
    ""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device=device)
        self.num_epochs = 1500
        print("\n" + "="*60)
        print("  Using SlimTransUNet Trainer")
        print("  - ViT Depth: 6 (reduced from 12)")
        print("  - Encoder/Decoder: Removed shallowest layer")
        print("="*60 + "\n")

    def set_deep_supervision_enabled(self, enabled: bool):
        if self.is_ddp:
            self.network.module.do_ds = enabled
        else:
            self.network.do_ds = enabled

    def build_network_architecture(self, *args, **kwargs):
        cm = self.configuration_manager
        dataset_json = self.dataset_json
        arch_kwargs = cm.network_arch_init_kwargs

        if 'kernel_sizes' in arch_kwargs:
            conv_kernel_sizes = arch_kwargs['kernel_sizes']
        else:
            conv_kernel_sizes = cm.configuration['architecture']['arch_kwargs']['kernel_sizes']

        pool_op_kernel_sizes = cm.pool_op_kernel_sizes

        if 'features_per_stage' in arch_kwargs:
            raw_features = arch_kwargs['features_per_stage']
            base_num_features = raw_features[0] if isinstance(raw_features, (list, tuple)) else raw_features
        else:
            base_num_features = 32

        if 'n_conv_per_stage' in arch_kwargs:
            raw_num_conv = arch_kwargs['n_conv_per_stage']
            num_conv_per_stage = raw_num_conv[0] if isinstance(raw_num_conv, (list, tuple)) else raw_num_conv
        else:
            num_conv_per_stage = 2

        if 'num_classes' in dataset_json:
            num_classes = dataset_json['num_classes']
        else:
            num_classes = len(dataset_json['labels'])

        self.enable_deep_supervision = False

        model = SlimTransUNet3D(
            input_channels=self.num_input_channels,
            base_num_features=base_num_features,
            num_classes=num_classes,
            num_pool=len(pool_op_kernel_sizes),
            num_conv_per_stage=num_conv_per_stage,
            feat_map_mul_on_downscale=2,
            conv_op=nn.Conv3d,
            norm_op=nn.InstanceNorm3d,
            norm_op_kwargs={'eps': 1e-5, 'affine': True},
            dropout_op=nn.Dropout3d,
            dropout_op_kwargs={'p': 0.0, 'inplace': True},
            nonlin=nn.LeakyReLU,
            nonlin_kwargs={'inplace': True},
            deep_supervision=False,
            pool_op_kernel_sizes=pool_op_kernel_sizes,
            conv_kernel_sizes=conv_kernel_sizes,
            patch_size=cm.patch_size,
            vit_depth=6,
            vit_hidden_size=768,
            vit_mlp_dim=3072,
            vit_num_heads=12
        )

        return model


# =============================================================================
# =============================================================================

def profile_slimtransunet_with_calflops(
        patch_size=(32, 192, 192),
        in_channels=1,
        out_channels=3,
        base_num_features=32,
        num_pool=6,
        num_conv_per_stage=2,
        vit_depth=6,
        vit_hidden_size=768,
        vit_mlp_dim=3072,
        vit_num_heads=12,
        warmup_runs=10,
        test_runs=100,
):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("\n" + "=" * 70)
    print("SlimTransUNet 3D Performance Profiling (calflops)")
    print("=" * 70)
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Patch size: {patch_size}")
    print(f"Input channels: {in_channels}, Output channels: {out_channels}")
    print(f"Base features: {base_num_features}, Num pool: {num_pool}")
    print(f"ViT: depth={vit_depth} (slim), hidden={vit_hidden_size}, mlp={vit_mlp_dim}, heads={vit_num_heads}")
    print("=" * 70)

    conv_kernel_sizes = [[3, 3, 3]] * (num_pool + 1)
    pool_op_kernel_sizes = [[2, 2, 2]] * num_pool

    print("\n[SlimTransUNet 3D] Building model...")
    model = SlimTransUNet3D(
        input_channels=in_channels,
        base_num_features=base_num_features,
        num_classes=out_channels,
        num_pool=num_pool,
        num_conv_per_stage=num_conv_per_stage,
        feat_map_mul_on_downscale=2,
        conv_op=nn.Conv3d,
        norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={'eps': 1e-5, 'affine': True},
        dropout_op=nn.Dropout3d,
        dropout_op_kwargs={'p': 0.0, 'inplace': True},
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={'inplace': True},
        deep_supervision=False,
        pool_op_kernel_sizes=pool_op_kernel_sizes,
        conv_kernel_sizes=conv_kernel_sizes,
        patch_size=list(patch_size),
        vit_depth=vit_depth,
        vit_hidden_size=vit_hidden_size,
        vit_mlp_dim=vit_mlp_dim,
        vit_num_heads=vit_num_heads
    ).to(device)

    model.eval()

    # ========================
    # ========================
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params_m = total_params / 1e6
    trainable_params_m = trainable_params / 1e6
    model_size_mb = total_params * 4 / 1024 / 1024

    print(f"\n[Parameters]")
    print(f"  Total Parameters:     {params_m:.3f} M")
    print(f"  Trainable Parameters: {trainable_params_m:.3f} M")
    print(f"  Model Size:           {model_size_mb:.3f} MB")

    # ========================
    # ========================
    print(f"\n[FLOPs Calculation - calflops]")
    gflops = 0.0

    try:
        from calflops import calculate_flops

        flops, macs, params = calculate_flops(
            model=model,
            input_shape=(1, in_channels, *patch_size),
            output_as_string=False,
            print_results=False
        )

        gflops = flops / 1e9
        gmacs = macs / 1e9

        print(f"  FLOPs:  {gflops:.3f} GFLOPs")
        print(f"  MACs:   {gmacs:.3f} GMACs")
        print(f"  Params: {params / 1e6:.3f} M (from calflops)")

    except ImportError:
        print("  [ERROR] calflops not installed! Run: pip install calflops")
    except Exception as e:
        print(f"  [ERROR] calflops failed: {e}")

    # ========================
    # ========================
    print(f"\n[Inference Time]")
    dummy_input = torch.randn(1, in_channels, *patch_size).to(device)

    if device.type == 'cuda':
        torch.cuda.synchronize()

        print(f"  Warming up ({warmup_runs} runs)...")
        for _ in range(warmup_runs):
            with torch.no_grad():
                _ = model(dummy_input)
        torch.cuda.synchronize()

        print(f"  Testing ({test_runs} runs)...")
        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)
        timings = []

        with torch.no_grad():
            for _ in range(test_runs):
                starter.record()
                _ = model(dummy_input)
                ender.record()
                torch.cuda.synchronize()
                timings.append(starter.elapsed_time(ender))

        inference_time = np.mean(timings)
        inference_std = np.std(timings)
    else:
        print(f"  Warming up ({warmup_runs} runs)...")
        for _ in range(warmup_runs):
            with torch.no_grad():
                _ = model(dummy_input)

        print(f"  Testing ({test_runs} runs)...")
        timings = []
        with torch.no_grad():
            for _ in range(test_runs):
                start = time.perf_counter()
                _ = model(dummy_input)
                timings.append((time.perf_counter() - start) * 1000)

        inference_time = np.mean(timings)
        inference_std = np.std(timings)

    print(f"  Mean: {inference_time:.3f} ms")
    print(f"  Std:  {inference_std:.3f} ms")

    # ========================
    # ========================
    gpu_memory_mb = 0.0
    if device.type == 'cuda':
        print(f"\n[GPU Memory]")
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            _ = model(dummy_input)
        gpu_memory_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
        print(f"  Peak Memory: {gpu_memory_mb:.3f} MB")

    # ========================
    # ========================
    results = {
        "Total Parameters (M)": round(params_m, 3),
        "Trainable Parameters (M)": round(trainable_params_m, 3),
        "Model Size (MB)": round(model_size_mb, 3),
        "GFLOPs": round(gflops, 3),
        "Inference Time (ms)": round(inference_time, 3),
        "Inference Std (ms)": round(inference_std, 3),
        "GPU Memory (MB)": round(gpu_memory_mb, 3),
    }

    print("\n" + "=" * 70)
    print("SlimTransUNet 3D PERFORMANCE SUMMARY")
    print("=" * 70)
    for key, val in results.items():
        print(f"  {key:25s}: {val}")
    print("=" * 70)

    return results


# =============================================================================
# =============================================================================

if __name__ == "__main__":
    results = profile_slimtransunet_with_calflops(
        patch_size=(32, 192, 192),
        in_channels=1,
        out_channels=3,
        base_num_features=32,
        num_pool=4,
        num_conv_per_stage=2,
        vit_depth=6,
        vit_hidden_size=768,
        vit_mlp_dim=3072,
        vit_num_heads=12,
        warmup_runs=10,
        test_runs=100,
    )
# =============================================================================
# =============================================================================

if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    results = profile_slimtransunet_with_calflops(
        patch_size=(48, 192, 192),
        in_channels=1,
        out_channels=3,
        base_num_features=32,
        num_pool=4,
        num_conv_per_stage=2,
        vit_depth=6,
        vit_hidden_size=768,
        vit_mlp_dim=3072,
        vit_num_heads=12,
        warmup_runs=10,
        test_runs=100,
    )

    print("\n" + "=" * 70)
    print("PEAK ALLOCATED MEMORY SUMMARY")
    print("=" * 70)
    print(f"  Patch Size: [48, 192, 192]")
    if torch.cuda.is_available():
        peak_memory_bytes = torch.cuda.max_memory_allocated()
        peak_memory_mb = peak_memory_bytes / (1024 ** 2)
        peak_memory_gb = peak_memory_bytes / (1024 ** 3)
        print(f"  Peak Allocated Memory: {peak_memory_bytes:,} bytes")
        print(f"  Peak Allocated Memory: {peak_memory_mb:.3f} MB")
        print(f"  Peak Allocated Memory: {peak_memory_gb:.3f} GB")

        reserved_memory_bytes = torch.cuda.max_memory_reserved()
        reserved_memory_mb = reserved_memory_bytes / (1024 ** 2)
        print(f"  Peak Reserved Memory:  {reserved_memory_mb:.3f} MB")
    else:
        print("  [INFO] CUDA not available, cannot measure GPU memory.")
    print("=" * 70)
