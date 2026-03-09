import numpy as np
import torch
from torch import nn

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager, ConfigurationManager

try:
    from nnunetv2.nets.nnFormer import nnFormer
except ImportError:
    nnFormer = None
    print("Error: Could not import nnFormer. Please ensure nnunetv2/nets/nnFormer.py exists.")


class nnUNetTrainer_SlimnnFormer(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device=device)

        self.initial_lr = 1e-4
        self.weight_decay = 1e-5
        self.num_epochs = 2000

        self._fix_patch_size_for_nnformer(multiple=32)

        self.enable_deep_supervision = False

    def _get_cfg(self):
        cfg = getattr(self, "configuration_manager", None)
        if isinstance(cfg, list):
            cfg = cfg[0]
        if isinstance(cfg, str):
            cfg = self.plans_manager.get_configuration(cfg)
        return cfg

    def _fix_patch_size_for_nnformer(self, multiple: int = 32):
        cfg = self._get_cfg()
        if cfg is None or not hasattr(cfg, "configuration"):
            return

        config_dict = cfg.configuration
        raw_patch_size = config_dict.get("patch_size", None)
        if raw_patch_size is None:
            return

        new_patch_size = [int(np.ceil(d / multiple) * multiple) for d in list(raw_patch_size)]

        if list(raw_patch_size) != new_patch_size:
            print(f"\n[nnFormer Trainer] Adjusting patch_size: {list(raw_patch_size)} -> {new_patch_size}")
            config_dict["patch_size"] = new_patch_size
            try:
                cfg.patch_size = new_patch_size
            except Exception:
                pass

    def build_network_architecture(self, plans_manager: PlansManager,
                                   dataset_json: dict,
                                   configuration_manager: ConfigurationManager,
                                   num_input_channels,
                                   num_segmentation_heads,
                                   enable_deep_supervision: bool = True) -> nn.Module:

        if nnFormer is None:
            raise RuntimeError("nnFormer class not found.")

        cfg = self._get_cfg()
        patch_size = cfg.configuration.get("patch_size", None)

        all_strides = cfg.pool_op_kernel_sizes

        if isinstance(all_strides[0], int):
            all_strides = [[s] * 3 for s in all_strides]

        ops = len(all_strides)
        if ops > 1:
            downsample_strides = all_strides[1:]
        else:
            downsample_strides = [[2, 2, 2], [2, 2, 2]]

        if len(downsample_strides) < 2:
            downsample_strides += [[2, 2, 2]] * (2 - len(downsample_strides))
        downsample_strides = downsample_strides[:2]

        encoder_depths = [2, 2, 2]

        print(f"Building nnFormer (reduced) with:")
        print(f" - patch_size: {patch_size}")
        print(f" - downsample_strides: {downsample_strides}")
        print(f" - encoder_depths: {encoder_depths}")

        self.enable_deep_supervision = enable_deep_supervision

        model = nnFormer(
            crop_size=patch_size,
            input_channels=num_input_channels,
            num_classes=num_segmentation_heads,
            deep_supervision=enable_deep_supervision,
            downsample_strides=downsample_strides,
            depths=encoder_depths
        )
        return model

    def set_deep_supervision_enabled(self, enabled: bool):
        pass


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
        elif isinstance(module, nn.Linear):
            conv_info.append({
                'type': 'linear',
                'in_features': module.in_features,
                'out_features': module.out_features,
                'output_shape': output.shape
            })

    hooks = []
    for module in model.modules():
        if isinstance(module, (nn.Conv3d, nn.ConvTranspose3d, nn.Linear)):
            hooks.append(module.register_forward_hook(hook_fn))

    with torch.no_grad():
        _ = model(dummy_input)

    for h in hooks:
        h.remove()

    total_flops = 0
    for info in conv_info:
        if info.get('type') == 'linear':
            batch_elements = 1
            for d in info['output_shape'][:-1]:
                batch_elements *= d
            flops = 2 * info['in_features'] * info['out_features'] * batch_elements
        else:
            k = info['kernel_size']
            if isinstance(k, int):
                k = (k, k, k)
            c_in = info['in_channels']
            c_out = info['out_channels']
            output_shape = info['output_shape']
            if len(output_shape) == 5:
                output_elements = output_shape[2] * output_shape[3] * output_shape[4]
            else:
                output_elements = 1
                for d in output_shape[2:]:
                    output_elements *= d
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
    except Exception as e:
        print(f"  [fvcore failed: {e}, using manual]")

    return _calculate_flops_manual(model, input_shape, device)


def _profile_single_model(model, patch_size, in_channels, device, warmup_runs=10, test_runs=100):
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


def profile_nnformer(
        patch_size=(64, 128, 128),
        in_channels=1,
        out_channels=3,
        warmup_runs=10,
        test_runs=100,
):
    if nnFormer is None:
        print("Error: nnFormer not available!")
        return None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    print(f"Patch size: {patch_size}")
    print(f"Input channels: {in_channels}, Output channels: {out_channels}")
    print("=" * 70)

    patch_size = tuple([int(np.ceil(d / 32) * 32) for d in patch_size])
    print(f"Adjusted patch size (multiple of 32): {patch_size}")

    print("\n[nnFormer - Reduced (3 Encoder Stages)]")
    model = nnFormer(
        crop_size=list(patch_size),
        input_channels=in_channels,
        num_classes=out_channels,
        deep_supervision=False,
        downsample_strides=[[2, 2, 2], [2, 2, 2]],
        depths=[2, 2, 2]
    ).to(device)
    model.eval()

    results = _profile_single_model(model, patch_size, in_channels, device, warmup_runs, test_runs)

    print("\n" + "=" * 70)
    print("nnFormer (REDUCED) PERFORMANCE SUMMARY")
    print("=" * 70)
    for key, val in results.items():
        print(f"  {key}: {val}")
    print("=" * 70)

    return results


# =============================================================================
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("nnFormer (Reduced - 3 Encoder Stages) Performance Profiling")
    print("=" * 70)

    results = profile_nnformer(
        patch_size=(96, 96, 96),
        in_channels=1,
        out_channels=3,
        warmup_runs=10,
        test_runs=100
    )
