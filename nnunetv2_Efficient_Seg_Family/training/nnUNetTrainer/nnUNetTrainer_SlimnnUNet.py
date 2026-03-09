
from copy import deepcopy
from typing import Union, List, Tuple
import numpy as np
import torch
from torch import nn
from pydoc import locate as pydoc_locate

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from dynamic_network_architectures.initialization.weight_init import InitWeights_He


class nnUNetTrainer_SlimnnUNet(nnUNetTrainer):
    ""

    N_LAYERS_TO_REMOVE = 2

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device=device)

        self.num_epochs = 2000

        original_pool = self.configuration_manager.pool_op_kernel_sizes
        original_n_stages = len(original_pool)
        self.target_n_stages = max(2, original_n_stages - self.N_LAYERS_TO_REMOVE)

        self.print_to_log_file(f"\n{'=' * 60}")
        self.print_to_log_file(f"[SlimnnUNet] 原始 stages: {original_n_stages}")
        self.print_to_log_file(f"[SlimnnUNet] 目标 stages: {self.target_n_stages}")
        self.print_to_log_file(f"[SlimnnUNet] 训练 epochs: {self.num_epochs}")
        self.print_to_log_file(f"{'=' * 60}\n")

        self._original_pool = [list(p) for p in original_pool]

        self._fix_all_configurations()

    def _do_i_compile(self):
        self.print_to_log_file("[SlimnnUNet] torch.compile 已禁用")
        return False

    def _fix_all_configurations(self):
        config = self.configuration_manager.configuration
        patch_size = self.configuration_manager.patch_size

        new_strides = self._compute_new_strides_factorized(
            self._original_pool, self.target_n_stages, patch_size
        )

        if new_strides is None or len(new_strides) == len(self._original_pool):
            self.print_to_log_file("[SlimnnUNet] 无需修改配置")
            return

        self.print_to_log_file(f"[SlimnnUNet] strides:")
        self.print_to_log_file(f"  原始: {self._original_pool}")
        self.print_to_log_file(f"  新的: {new_strides}")

        arch_kwargs = config['architecture']['arch_kwargs']

        # 2.1 n_stages
        arch_kwargs['n_stages'] = self.target_n_stages
        self.print_to_log_file(f"[SlimnnUNet] n_stages -> {self.target_n_stages}")

        # 2.2 strides
        if 'strides' in arch_kwargs:
            arch_kwargs['strides'] = new_strides

        # 2.3 features_per_stage
        if 'features_per_stage' in arch_kwargs and arch_kwargs['features_per_stage']:
            orig = list(arch_kwargs['features_per_stage'])
            arch_kwargs['features_per_stage'] = self._compute_new_features(orig, self.target_n_stages)
            self.print_to_log_file(f"[SlimnnUNet] features: {orig} -> {arch_kwargs['features_per_stage']}")

        # 2.4 kernel_sizes
        if 'kernel_sizes' in arch_kwargs and arch_kwargs['kernel_sizes']:
            orig = list(arch_kwargs['kernel_sizes'])
            arch_kwargs['kernel_sizes'] = self._truncate_list(orig, self.target_n_stages)
            self.print_to_log_file(f"[SlimnnUNet] kernel_sizes: {orig} -> {arch_kwargs['kernel_sizes']}")

        # 2.5 n_conv_per_stage (encoder)
        if 'n_conv_per_stage' in arch_kwargs and arch_kwargs['n_conv_per_stage']:
            orig = list(arch_kwargs['n_conv_per_stage'])
            arch_kwargs['n_conv_per_stage'] = self._truncate_list(orig, self.target_n_stages)
            self.print_to_log_file(f"[SlimnnUNet] n_conv_per_stage: {orig} -> {arch_kwargs['n_conv_per_stage']}")

        decoder_len = self.target_n_stages - 1
        if 'n_conv_per_stage_decoder' in arch_kwargs and arch_kwargs['n_conv_per_stage_decoder']:
            orig = list(arch_kwargs['n_conv_per_stage_decoder'])
            arch_kwargs['n_conv_per_stage_decoder'] = self._truncate_list(orig, decoder_len)
            self.print_to_log_file(
                f"[SlimnnUNet] n_conv_per_stage_decoder: {orig} -> {arch_kwargs['n_conv_per_stage_decoder']}")

        self._validate_configuration()

    def _validate_configuration(self):
        pool = self.configuration_manager.pool_op_kernel_sizes
        patch = self.configuration_manager.patch_size
        arch_kwargs = self.configuration_manager.configuration['architecture']['arch_kwargs']

        self.print_to_log_file(f"\n[SlimnnUNet] ========== 配置验证 ==========")
        self.print_to_log_file(f"  Patch size: {patch}")
        self.print_to_log_file(f"  n_stages: {arch_kwargs.get('n_stages')}")
        self.print_to_log_file(f"  strides: {pool}")
        self.print_to_log_file(f"  features: {arch_kwargs.get('features_per_stage')}")

        n = arch_kwargs.get('n_stages')
        checks = [
            ('strides', len(pool), n),
            ('features_per_stage', len(arch_kwargs.get('features_per_stage', [])), n),
            ('kernel_sizes', len(arch_kwargs.get('kernel_sizes', [])), n),
            ('n_conv_per_stage', len(arch_kwargs.get('n_conv_per_stage', [])), n),
            ('n_conv_per_stage_decoder', len(arch_kwargs.get('n_conv_per_stage_decoder', [])), n - 1),
        ]

        for name, actual, expected in checks:
            if actual != expected:
                self.print_to_log_file(f"  ❌ {name}: 长度 {actual}, 期望 {expected}")
            else:
                self.print_to_log_file(f"  ✓ {name}: {actual}")

        size = list(patch)
        for i, s in enumerate(pool):
            s_list = list(s) if hasattr(s, '__iter__') else [s] * len(size)
            size = [size[d] // s_list[d] for d in range(len(size))]
        self.print_to_log_file(f"  Bottleneck 大小: {size}")
        self.print_to_log_file(f"{'=' * 50}\n")

    # =========================================================================
    # =========================================================================

    @staticmethod
    def _prime_factors(n: int) -> List[int]:
        factors = []
        d = 2
        while d * d <= n:
            while n % d == 0:
                factors.append(d)
                n //= d
            d += 1
        if n > 1:
            factors.append(n)
        return factors

    @staticmethod
    def _distribute_factors(factors: List[int], n_buckets: int) -> List[int]:
        if not factors:
            return [1] * n_buckets
        factors = sorted(factors, reverse=True)
        buckets = [1] * n_buckets
        for f in factors:
            min_idx = min(range(n_buckets), key=lambda i: buckets[i])
            buckets[min_idx] *= f
        return sorted(buckets)

    @staticmethod
    def _compute_new_strides_factorized(original_strides: list, target_n_stages: int, patch_size: list = None) -> list:
        if original_strides is None or len(original_strides) <= target_n_stages:
            return original_strides

        original_strides = [list(s) if hasattr(s, '__iter__') else [s, s, s] for s in original_strides]
        n_dims = len(original_strides[0])

        total_downsample = [1] * n_dims
        for stride in original_strides:
            for d in range(n_dims):
                total_downsample[d] *= stride[d]

        print(f"[SlimnnUNet] 原始总下采样倍率: {total_downsample}")

        n_downsample_stages = target_n_stages - 1

        new_strides_per_dim = []
        for d in range(n_dims):
            total = total_downsample[d]
            if total == 1:
                new_strides_per_dim.append([1] * n_downsample_stages)
            else:
                factors = nnUNetTrainer_SlimnnUNet._prime_factors(total)
                distributed = nnUNetTrainer_SlimnnUNet._distribute_factors(factors, n_downsample_stages)
                new_strides_per_dim.append(distributed)

        new_strides = [[1] * n_dims]
        for stage_idx in range(n_downsample_stages):
            stride = [new_strides_per_dim[d][stage_idx] for d in range(n_dims)]
            new_strides.append(stride)

        actual_total = [1] * n_dims
        for stride in new_strides:
            for d in range(n_dims):
                actual_total[d] *= stride[d]

        print(f"[SlimnnUNet] 新 strides: {new_strides}")
        print(f"[SlimnnUNet] 新总下采样倍率: {actual_total}")
        print(f"  ✓ 下采样倍率匹配" if actual_total == total_downsample else f"  ⚠️ 下采样倍率不匹配!")

        return new_strides

    @staticmethod
    def _compute_new_features(original_features: list, target_n_stages: int) -> list:
        if original_features is None or len(original_features) <= target_n_stages:
            return original_features
        indices = np.linspace(0, len(original_features) - 1, target_n_stages, dtype=int)
        return [original_features[i] for i in indices]

    @staticmethod
    def _truncate_list(lst: list, target_len: int) -> list:
        if lst is None or len(lst) <= target_len:
            return lst
        indices = np.linspace(0, len(lst) - 1, target_len, dtype=int)
        return [lst[i] for i in indices]


def profile_original_nnunet_with_calflops(
        patch_size=(32, 192, 192),
        in_channels=1,
        out_channels=3,
        n_stages=6,
        features_per_stage=(32, 64, 128, 256, 320, 320),
        conv_kernel_sizes=None,
        strides=None,
        n_conv_per_stage=(2, 2, 2, 2, 2, 2),  # 6 stages
        n_conv_per_stage_decoder=(2, 2, 2, 2, 2),
        warmup_runs=10,
        test_runs=100,
):
    ""
    import time

    try:
        from dynamic_network_architectures.architectures.unet import PlainConvUNet
    except ImportError:
        print("Error: dynamic_network_architectures not installed!")
        return None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("\n" + "=" * 70)
    print("Original nnUNet Performance Profiling (calflops)")
    print("=" * 70)
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Patch size: {patch_size}")
    print(f"Input channels: {in_channels}, Output channels: {out_channels}")
    print(f"N stages: {n_stages}")
    print(f"Features per stage: {features_per_stage}")
    print("=" * 70)

    if conv_kernel_sizes is None:
        conv_kernel_sizes = [[3, 3, 3]] * n_stages

    if strides is None:
        strides = [[1, 1, 1]] + [[2, 2, 2]] * (n_stages - 1)

    print(f"\n[Original nnUNet] Building model...")
    print(f"  - n_stages: {n_stages}")
    print(f"  - strides: {strides}")
    print(f"  - features: {features_per_stage}")

    model = PlainConvUNet(
        input_channels=in_channels,
        n_stages=n_stages,
        features_per_stage=features_per_stage,
        conv_op=nn.Conv3d,
        kernel_sizes=conv_kernel_sizes,
        strides=strides,
        n_conv_per_stage=n_conv_per_stage,
        num_classes=out_channels,
        n_conv_per_stage_decoder=n_conv_per_stage_decoder,
        conv_bias=True,
        norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={'eps': 1e-5, 'affine': True},
        dropout_op=None,
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={'inplace': True},
        deep_supervision=False,
        nonlin_first=False
    ).to(device)

    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    params_m = total_params / 1e6
    model_size_mb = total_params * 4 / 1024 / 1024

    print(f"\n[Parameters]")
    print(f"  Total Parameters: {params_m:.3f} M")
    print(f"  Model Size:       {model_size_mb:.3f} MB")

    # 2. FLOPs
    print(f"\n[FLOPs Calculation - calflops]")
    gflops = 0.0
    try:
        from calflops import calculate_flops
        flops, macs, _ = calculate_flops(
            model=model,
            input_shape=(1, in_channels, *patch_size),
            output_as_string=False,
            print_results=False
        )
        gflops = flops / 1e9
        print(f"  FLOPs: {gflops:.3f} GFLOPs")
        print(f"  MACs:  {macs / 1e9:.3f} GMACs")
    except Exception as e:
        print(f"  [ERROR] {e}")

    print(f"\n[Inference Time]")
    dummy_input = torch.randn(1, in_channels, *patch_size).to(device)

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

        inference_time = np.mean(timings)
        inference_std = np.std(timings)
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
        inference_time = np.mean(timings)
        inference_std = np.std(timings)

    print(f"  Mean: {inference_time:.3f} ms")
    print(f"  Std:  {inference_std:.3f} ms")

    gpu_memory_mb = 0.0
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            _ = model(dummy_input)
        gpu_memory_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
        print(f"\n[GPU Memory]")
        print(f"  Peak Memory: {gpu_memory_mb:.3f} MB")

    results = {
        "Parameters (M)": round(params_m, 3),
        "Model Size (MB)": round(model_size_mb, 3),
        "GFLOPs": round(gflops, 3),
        "Inference Time (ms)": round(inference_time, 3),
        "GPU Memory (MB)": round(gpu_memory_mb, 3),
    }

    print("\n" + "=" * 70)
    print("Original nnUNet PERFORMANCE SUMMARY")
    print("=" * 70)
    for k, v in results.items():
        print(f"  {k:25s}: {v}")
    print("=" * 70)

    return results


def profile_slimnnunet_with_calflops(
        patch_size=(32, 192, 192),
        in_channels=1,
        out_channels=3,
        n_stages=4,
        features_per_stage=(32, 64, 128, 256),
        conv_kernel_sizes=None,
        strides=None,
        n_conv_per_stage=(2, 2, 2, 2),
        n_conv_per_stage_decoder=(2, 2, 2),
        warmup_runs=10,
        test_runs=100,
):
    ""
    import time

    try:
        from dynamic_network_architectures.architectures.unet import PlainConvUNet
    except ImportError:
        print("Error: dynamic_network_architectures not installed!")
        print("Install with: pip install dynamic-network-architectures")
        return None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("\n" + "=" * 70)
    print("SlimnnUNet Performance Profiling (calflops)")
    print("=" * 70)
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Patch size: {patch_size}")
    print(f"Input channels: {in_channels}, Output channels: {out_channels}")
    print(f"N stages: {n_stages}")
    print(f"Features per stage: {features_per_stage}")
    print(f"N conv per stage (encoder): {n_conv_per_stage}")
    print(f"N conv per stage (decoder): {n_conv_per_stage_decoder}")
    print("=" * 70)

    if conv_kernel_sizes is None:
        conv_kernel_sizes = [[3, 3, 3]] * n_stages

    if strides is None:
        strides = [[1, 1, 1]] + [[2, 2, 2]] * (n_stages - 1)

    print("\n[SlimnnUNet] Building model...")
    print(f"  - strides: {strides}")
    print(f"  - kernel_sizes: {conv_kernel_sizes}")

    model = PlainConvUNet(
        input_channels=in_channels,
        n_stages=n_stages,
        features_per_stage=features_per_stage,
        conv_op=nn.Conv3d,
        kernel_sizes=conv_kernel_sizes,
        strides=strides,
        n_conv_per_stage=n_conv_per_stage,
        num_classes=out_channels,
        n_conv_per_stage_decoder=n_conv_per_stage_decoder,
        conv_bias=True,
        norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={'eps': 1e-5, 'affine': True},
        dropout_op=None,
        dropout_op_kwargs=None,
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={'inplace': True},
        deep_supervision=False,
        nonlin_first=False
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
        print("  [ERROR] calflops not installed!")
        print("  Please install: pip install calflops")
    except Exception as e:
        print(f"  [ERROR] calflops failed: {e}")

    # ========================
    # ========================
    print(f"\n[Inference Time]")
    dummy_input = torch.randn(1, in_channels, *patch_size).to(device)

    if device.type == 'cuda':
        torch.cuda.synchronize()

        # Warmup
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
        inference_min = np.min(timings)
        inference_max = np.max(timings)

    else:
        import time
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
        inference_min = np.min(timings)
        inference_max = np.max(timings)

    print(f"  Mean:   {inference_time:.3f} ms")
    print(f"  Std:    {inference_std:.3f} ms")
    print(f"  Min:    {inference_min:.3f} ms")
    print(f"  Max:    {inference_max:.3f} ms")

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
    print("SlimnnUNet PERFORMANCE SUMMARY")
    print("=" * 70)
    for key, val in results.items():
        print(f"  {key:25s}: {val}")
    print("=" * 70)

    return results

if __name__ == "__main__":

    print("\n>>> Original nnUNet (6 stages)")
    results_original = profile_original_nnunet_with_calflops(
        patch_size=(32, 192, 192),
        in_channels=1,
        out_channels=3,
        n_stages=6,
        features_per_stage=(32, 64, 128, 256, 320, 320),
        n_conv_per_stage=(2, 2, 2, 2, 2, 2),
        n_conv_per_stage_decoder=(2, 2, 2, 2, 2),
    )

    # SlimnnUNet (4 stages)
    print("\n>>> SlimnnUNet (4 stages)")
    results_slim = profile_slimnnunet_with_calflops(
        patch_size=(32, 192, 192),
        in_channels=1,
        out_channels=3,
        n_stages=4,
        features_per_stage=(32, 64, 128, 256),
        n_conv_per_stage=(2, 2, 2, 2),
        n_conv_per_stage_decoder=(2, 2, 2),
    )

    print("\n" + "=" * 70)
    print("COMPARISON: Original nnUNet vs SlimnnUNet")
    print("=" * 70)
    print(f"{'Metric':<25s} {'Original (6)':>15s} {'Slim (4)':>15s} {'Ratio':>10s}")
    print("-" * 70)
    for key in results_original.keys():
        orig = results_original[key]
        slim = results_slim[key]
        ratio = slim / orig if orig > 0 else 0
        print(f"{key:<25s} {orig:>15.3f} {slim:>15.3f} {ratio:>9.2f}x")
    print("=" * 70)
