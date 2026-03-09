# nnUNetTrainer_SlimnnUNet.py

from typing import Union, Type, List, Tuple
import torch
from torch import nn
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.dropout import _DropoutNd

from dynamic_network_architectures.building_blocks.helper import convert_conv_op_to_dim
from dynamic_network_architectures.building_blocks.plain_conv_encoder import PlainConvEncoder
from dynamic_network_architectures.building_blocks.unet_decoder import UNetDecoder
from dynamic_network_architectures.initialization.weight_init import InitWeights_He

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


# =============================================================================
# =============================================================================

class SlimUNet(nn.Module):
    def __init__(self,
                 input_channels: int,
                 n_stages: int,
                 features_per_stage: Union[int, List[int], Tuple[int, ...]],
                 conv_op: Type[_ConvNd],
                 kernel_sizes: Union[int, List[int], Tuple[int, ...]],
                 strides: Union[int, List[int], Tuple[int, ...]],
                 n_conv_per_stage: Union[int, List[int], Tuple[int, ...]],
                 num_classes: int,
                 n_conv_per_stage_decoder: Union[int, Tuple[int, ...], List[int]],
                 conv_bias: bool = False,
                 norm_op: Union[None, Type[nn.Module]] = None,
                 norm_op_kwargs: dict = None,
                 dropout_op: Union[None, Type[_DropoutNd]] = None,
                 dropout_op_kwargs: dict = None,
                 nonlin: Union[None, Type[torch.nn.Module]] = None,
                 nonlin_kwargs: dict = None,
                 deep_supervision: bool = False,
                 nonlin_first: bool = False
                 ):
        super().__init__()

        if isinstance(n_conv_per_stage, int):
            n_conv_per_stage = [n_conv_per_stage] * n_stages
        if isinstance(n_conv_per_stage_decoder, int):
            n_conv_per_stage_decoder = [n_conv_per_stage_decoder] * (n_stages - 1)

        self.encoder = PlainConvEncoder(
            input_channels=input_channels,
            n_stages=n_stages,
            features_per_stage=features_per_stage,
            conv_op=conv_op,
            kernel_sizes=kernel_sizes,
            strides=strides,
            n_conv_per_stage=n_conv_per_stage,
            conv_bias=conv_bias,
            norm_op=norm_op,
            norm_op_kwargs=norm_op_kwargs,
            dropout_op=dropout_op,
            dropout_op_kwargs=dropout_op_kwargs,
            nonlin=nonlin,
            nonlin_kwargs=nonlin_kwargs,
            return_skips=True,
            nonlin_first=nonlin_first
        )

        self.decoder = UNetDecoder(
            encoder=self.encoder,
            num_classes=num_classes,
            n_conv_per_stage=n_conv_per_stage_decoder,
            deep_supervision=deep_supervision,
            nonlin_first=nonlin_first
        )

    def forward(self, x):
        skips = self.encoder(x)
        return self.decoder(skips)

    def compute_conv_feature_map_size(self, input_size):
        assert len(input_size) == convert_conv_op_to_dim(self.encoder.conv_op)
        return (self.encoder.compute_conv_feature_map_size(input_size) +
                self.decoder.compute_conv_feature_map_size(input_size))

    @staticmethod
    def initialize(module):
        InitWeights_He(1e-2)(module)


# =============================================================================
# =============================================================================

class nnUNetTrainer_SlimnnUNet(nnUNetTrainer):

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        ""
        super().__init__(plans, configuration, fold, dataset_json, device=device)

        # ═══════════════════════════════════════════
        # ═══════════════════════════════════════════
        self.num_epochs = 2500

    @staticmethod
    def build_network_architecture(architecture_class_name: str,
                                   arch_init_kwargs: dict,
                                   arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        n_stages = 4
        features_per_stage = [32, 64, 128, 256]
        kernel_sizes = [[1, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3]]
        strides = [[1, 1, 1], [1, 2, 2], [2, 2, 2], [2, 2, 2]]
        n_conv_per_stage = [2, 2, 2, 2]
        n_conv_per_stage_decoder = [2, 2, 2]

        network = SlimUNet(
            input_channels=num_input_channels,
            n_stages=n_stages,
            features_per_stage=features_per_stage,
            conv_op=nn.Conv3d,
            kernel_sizes=kernel_sizes,
            strides=strides,
            n_conv_per_stage=n_conv_per_stage,
            num_classes=num_output_channels,
            n_conv_per_stage_decoder=n_conv_per_stage_decoder,
            conv_bias=True,
            norm_op=nn.InstanceNorm3d,
            norm_op_kwargs={'eps': 1e-5, 'affine': True},
            dropout_op=None,
            dropout_op_kwargs=None,
            nonlin=nn.LeakyReLU,
            nonlin_kwargs={'inplace': True},
            deep_supervision=enable_deep_supervision,
            nonlin_first=False
        )
        network.apply(network.initialize)
        return network


# =============================================================================
# =============================================================================

def _calculate_flops_manual(model, input_shape, device):
    dummy_input = torch.randn(1, *input_shape).to(device)
    conv_info = []

    def hook_fn(module, input, output):
        if isinstance(module, (nn.Conv3d, nn.ConvTranspose3d)):
            conv_info.append({
                'in_channels': module.in_channels,
                'out_channels': module.out_channels,
                'kernel_size': module.kernel_size,
                'output_shape': output.shape
            })

    hooks = []
    for module in model.modules():
        if isinstance(module, (nn.Conv3d, nn.ConvTranspose3d)):
            hooks.append(module.register_forward_hook(hook_fn))

    with torch.no_grad():
        _ = model(dummy_input)

    for h in hooks:
        h.remove()

    total_flops = 0
    for info in conv_info:
        k = info['kernel_size']
        if isinstance(k, int):
            k = (k, k, k)
        c_in = info['in_channels']
        c_out = info['out_channels']
        output_shape = info['output_shape']
        output_elements = output_shape[2] * output_shape[3] * output_shape[4]
        flops = 2 * k[0] * k[1] * k[2] * c_in * c_out * output_elements
        total_flops += flops

    return total_flops / 1e9


def _calculate_flops_safe(model, input_shape, device):
    try:
        from fvcore.nn import FlopCountAnalysis
        dummy_input = torch.randn(1, *input_shape).to(device)
        with torch.no_grad():
            flops = FlopCountAnalysis(model, dummy_input)
        print(f"  [FLOPs: fvcore]")
        return flops.total() / 1e9
    except:
        pass

    print(f"  [FLOPs: manual]")
    return _calculate_flops_manual(model, input_shape, device)


# =============================================================================
# =============================================================================

def _profile_single_model(model, patch_size, in_channels, device, warmup_runs, test_runs):
    import time

    dummy_input = torch.randn(1, in_channels, *patch_size).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    params_m = total_params / 1e6
    model_size_mb = total_params * 4 / 1024 / 1024

    gflops = _calculate_flops_safe(model, (in_channels, *patch_size), device)

    if device.type == 'cuda':
        torch.cuda.synchronize()
        for _ in range(warmup_runs):
            with torch.no_grad():
                _ = model(dummy_input)
        torch.cuda.synchronize()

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

        inference_time = sum(timings) / len(timings)
    else:
        for _ in range(warmup_runs):
            with torch.no_grad():
                _ = model(dummy_input)
        timings = []
        with torch.no_grad():
            for _ in range(test_runs):
                start = time.perf_counter()
                _ = model(dummy_input)
                timings.append((time.perf_counter() - start) * 1000)
        inference_time = sum(timings) / len(timings)

    print(f"  Parameters (M):      {params_m:.3f}")
    print(f"  GFLOPs:              {gflops:.3f}")
    print(f"  Model Size (MB):     {model_size_mb:.3f}")
    print(f"  Inference Time (ms): {inference_time:.3f}")

    return {
        "Parameters (M)": round(params_m, 3),
        "GFLOPs": round(gflops, 3),
        "Model Size (MB)": round(model_size_mb, 3),
        "Inference Time (ms)": round(inference_time, 3),
    }


def profile_model_for_paper(
        patch_size=(48, 192, 192),
        in_channels=1,
        out_channels=3,
        warmup_runs=10,
        test_runs=100,
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    print(f"Patch size: {patch_size}")
    print("=" * 70)

    # SlimUNet (4 stages)
    print("\n[SlimUNet - 4 stages]")
    slim_model = SlimUNet(
        input_channels=in_channels, n_stages=4,
        features_per_stage=[32, 64, 128, 256], conv_op=nn.Conv3d,
        kernel_sizes=[[1,3,3],[3,3,3],[3,3,3],[3,3,3]],
        strides=[[1,1,1],[1,2,2],[2,2,2],[2,2,2]],
        n_conv_per_stage=[2,2,2,2], num_classes=out_channels,
        n_conv_per_stage_decoder=[2,2,2], conv_bias=True,
        norm_op=nn.InstanceNorm3d, norm_op_kwargs={'eps':1e-5,'affine':True},
        nonlin=nn.LeakyReLU, nonlin_kwargs={'inplace':True},
        deep_supervision=False
    ).to(device).eval()
    slim_results = _profile_single_model(slim_model, patch_size, in_channels, device, warmup_runs, test_runs)

    # Original (6 stages)
    print("\n[Original PlainConvUNet - 6 stages]")
    orig_model = SlimUNet(
        input_channels=in_channels, n_stages=6,
        features_per_stage=[32,64,128,256,320,320], conv_op=nn.Conv3d,
        kernel_sizes=[[1,3,3],[3,3,3],[3,3,3],[3,3,3],[3,3,3],[3,3,3]],
        strides=[[1,1,1],[1,2,2],[2,2,2],[2,2,2],[2,2,2],[1,2,2]],
        n_conv_per_stage=[2,2,2,2,2,2], num_classes=out_channels,
        n_conv_per_stage_decoder=[2,2,2,2,2], conv_bias=True,
        norm_op=nn.InstanceNorm3d, norm_op_kwargs={'eps':1e-5,'affine':True},
        nonlin=nn.LeakyReLU, nonlin_kwargs={'inplace':True},
        deep_supervision=False
    ).to(device).eval()
    orig_results = _profile_single_model(orig_model, patch_size, in_channels, device, warmup_runs, test_runs)

    print("\n" + "=" * 70)
    print("COMPARISON TABLE")
    print("=" * 70)
    print(f"{'Metric':<25} {'Original(6)':<18} {'Slim(4)':<18} {'Reduction':<12}")
    print("-" * 70)
    for key in slim_results:
        o, s = orig_results[key], slim_results[key]
        r = (1 - s/o) * 100 if o > 0 else 0
        print(f"{key:<25} {o:<18.3f} {s:<18.3f} {r:>8.1f}%")
    print("=" * 70)

    return {"slim": slim_results, "original": orig_results}


# =============================================================================
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("SlimUNet Performance Profiling")
    print("=" * 70)

    results = profile_model_for_paper(
        patch_size=(96, 96, 96),
        in_channels=1,
        out_channels=3,
    )
