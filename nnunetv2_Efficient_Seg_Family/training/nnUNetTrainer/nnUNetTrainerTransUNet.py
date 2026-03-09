from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from torch import nn
import torch
from nnunetv2.nets.transunet_3d import Generic_TransUNet_3D
import numpy as np
class nnUNetTrainerTransUNet(nnUNetTrainer):
    """
    TransUNet 3D Trainer.
    Correctly extracts configuration using self.configuration_manager.
    """

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        ""
        super().__init__(plans, configuration, fold, dataset_json, device=device)
        self.num_epochs = 1500

    def set_deep_supervision_enabled(self, enabled: bool):
        ""
        if self.is_ddp:
            self.network.module.do_ds = enabled
        else:
            self.network.do_ds = enabled

    def build_network_architecture(self, *args, **kwargs):
        import torch
        import torch.nn as nn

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
            if isinstance(raw_num_conv, (list, tuple)):
                num_conv_per_stage = raw_num_conv[0]
            else:
                num_conv_per_stage = raw_num_conv
        else:
            num_conv_per_stage = 2

        self.enable_deep_supervision = False

        model = Generic_TransUNet_3D(
            input_channels=self.num_input_channels,
            base_num_features=base_num_features,
            num_classes=dataset_json['num_classes'] if 'num_classes' in dataset_json else len(dataset_json['labels']),
            num_pool=len(pool_op_kernel_sizes),
            num_conv_per_stage=num_conv_per_stage,
            feat_map_mul_on_downscale=2,

            conv_op=nn.Conv3d,
            norm_op=nn.InstanceNorm3d,
            norm_op_kwargs={'eps': 1e-5, 'affine': True},
            dropout_op=nn.Dropout3d,
            dropout_op_kwargs=None,
            nonlin=nn.LeakyReLU,
            nonlin_kwargs={'inplace': True},

            deep_supervision=False,

            pool_op_kernel_sizes=pool_op_kernel_sizes,
            conv_kernel_sizes=conv_kernel_sizes,
            patch_size=cm.patch_size,

            vit_depth=12,
            vit_hidden_size=768,
            vit_mlp_dim=3072,
            vit_num_heads=12
        )

        return model


# =============================================================================
# =============================================================================

def profile_transunet_with_calflops(
        patch_size=(32, 128, 128),
        in_channels=1,
        out_channels=3,
        base_num_features=32,
        num_pool=5,
        num_conv_per_stage=2,
        vit_depth=12,
        vit_hidden_size=768,
        vit_mlp_dim=3072,
        vit_num_heads=12,
        warmup_runs=10,
        test_runs=100,
):
    ""
    import time

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("\n" + "=" * 70)
    print("TransUNet 3D Performance Profiling (calflops)")
    print("=" * 70)
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Patch size: {patch_size}")
    print(f"Input channels: {in_channels}, Output channels: {out_channels}")
    print(f"Base features: {base_num_features}, Num pool: {num_pool}")
    print(f"ViT: depth={vit_depth}, hidden={vit_hidden_size}, mlp={vit_mlp_dim}, heads={vit_num_heads}")
    print("=" * 70)

    conv_kernel_sizes = [[3, 3, 3]] * (num_pool + 1)
    pool_op_kernel_sizes = [[2, 2, 2]] * num_pool

    print("\n[TransUNet 3D] Building model...")
    model = Generic_TransUNet_3D(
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
        dropout_op_kwargs=None,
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
        "Model Size (MB)": round(model_size_mb, 3),
        "GFLOPs": round(gflops, 3),
        "Inference Time (ms)": round(inference_time, 3),
        "Inference Std (ms)": round(inference_std, 3),
        "GPU Memory (MB)": round(gpu_memory_mb, 3),
    }

    print("\n" + "=" * 70)
    print("TransUNet 3D PERFORMANCE SUMMARY")
    print("=" * 70)
    for key, val in results.items():
        print(f"  {key:25s}: {val}")
    print("=" * 70)

    return results


# =============================================================================
# =============================================================================

if __name__ == "__main__":
    results = profile_transunet_with_calflops(
        patch_size=(32, 192, 192),
        in_channels=1,
        out_channels=3,
        base_num_features=32,
        num_pool=5,
        num_conv_per_stage=2,
        vit_depth=12,
        vit_hidden_size=768,
        vit_mlp_dim=3072,
        vit_num_heads=12,
        warmup_runs=10,
        test_runs=100,
    )
