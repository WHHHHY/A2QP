from __future__ import annotations

from typing import Any, List, Tuple, Union
import torch
from torch import nn

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


# ---- robust import for MedNeXt create_mednext_v1 ----
def _import_create_mednext_v1():
    # most common
    try:
        from nnunet_mednext import create_mednext_v1
        return create_mednext_v1
    except Exception:
        pass

    # fallbacks (different repo layouts)
    candidates = [
        "nnunet_mednext.mednextv1",
        "nnunet_mednext.network_architecture.mednextv1",
        "nnunet_mednext.network_architecture.mednext_v1",
    ]
    for m in candidates:
        try:
            mod = __import__(m, fromlist=["create_mednext_v1"])
            return getattr(mod, "create_mednext_v1")
        except Exception:
            continue

    raise ImportError(
        "Cannot import create_mednext_v1. "
        "Please install MedNeXt in the SAME env, e.g.: "
        "git clone https://github.com/MIC-DKFZ/MedNeXt.git && cd MedNeXt && pip install -e ."
    )


create_mednext_v1 = _import_create_mednext_v1()


class _MedNeXtOutputAdapter(nn.Module):
    ""
    def __init__(self, net: nn.Module, deep_supervision: bool):
        super().__init__()
        self.net = net
        self.deep_supervision = deep_supervision


    def set_deep_supervision(self, enabled: bool):
        self.deep_supervision = enabled

    @staticmethod
    def _spatial_numel(t: torch.Tensor) -> int:
        n = 1
        for s in t.shape[2:]:
            n *= int(s)
        return n

    def forward(self, x: torch.Tensor):
        out = self.net(x)

        if isinstance(out, (list, tuple)):
            outs = list(out)
            outs.sort(key=self._spatial_numel, reverse=True)
            return outs if self.deep_supervision else outs[0]

        return out


class nnUNetTrainer_MedNeXt(nnUNetTrainer):
    ""

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda")
    ):
        super().__init__(plans, configuration, fold, dataset_json, device=device)

        self.enable_deep_supervision = False

        self.num_epochs = 2000
    def build_network_architecture(
        self,
        plans_manager: Any,
        dataset_json: dict,
        configuration_manager: Any,
        num_input_channels: int,
        num_segmentation_heads: int,
        enable_deep_supervision: bool = True
    ) -> nn.Module:
        try:
            net = create_mednext_v1(
                num_input_channels=num_input_channels,
                num_classes=num_segmentation_heads,
                model_id="M",
                kernel_size=3,
                deep_supervision=enable_deep_supervision
            )
        except TypeError:
            net = create_mednext_v1(
                num_channels=num_input_channels,
                num_classes=num_segmentation_heads,
                model_id="M",
                kernel_size=3,
                deep_supervision=enable_deep_supervision
            )

        return _MedNeXtOutputAdapter(net, deep_supervision=enable_deep_supervision)

    def set_deep_supervision_enabled(self, enabled: bool):
        ""
        self.enable_deep_supervision = enabled
        if hasattr(self, "network") and hasattr(self.network, "set_deep_supervision"):
            self.network.set_deep_supervision(enabled)
