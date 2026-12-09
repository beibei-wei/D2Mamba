import torch
from torch import nn

if __package__:
    from .DDFE import DDFE
    from .MFF import MFF
    from .MFI import CrossModalInteraction
else:
    from DDFE import DDFE
    from MFF import MFF
    from MFI import CrossModalInteraction


class InteractionExtractionStage(nn.Module):
    def __init__(
            self,
            channels,
            hidden=16,
            levels=1,
            d_state=16,
            expand=2.,
            dropout=0.,
            bias=False,
            **kwargs,
    ):
        super().__init__()
        self.interaction = CrossModalInteraction(
            channels=channels,
            hidden=hidden,
            levels=levels,
        )
        self.vis_extractors = nn.ModuleList([
            DDFE(
                d_model=channels,
                d_state=d_state,
                expand=expand,
                dropout=dropout,
                bias=bias,
                **kwargs,
            )
            for _ in range(levels)
        ])
        self.ir_extractors = nn.ModuleList([
            DDFE(
                d_model=channels,
                d_state=d_state,
                expand=expand,
                dropout=dropout,
                bias=bias,
                **kwargs,
            )
            for _ in range(levels)
        ])

    @staticmethod
    def _to_channels_last(x):
        return x.permute(0, 2, 3, 1).contiguous()

    @staticmethod
    def _to_channels_first(x):
        return x.permute(0, 3, 1, 2).contiguous()

    def forward(self, vis_list, ir_list):
        vis_list, ir_list = self.interaction(vis_list, ir_list)

        next_vis = []
        next_ir = []
        for vis, ir, vis_ddfe, ir_ddfe in zip(
                vis_list,
                ir_list,
                self.vis_extractors,
                self.ir_extractors,
        ):
            vis = vis_ddfe(self._to_channels_last(vis))
            ir = ir_ddfe(self._to_channels_last(ir))
            next_vis.append(self._to_channels_first(vis))
            next_ir.append(self._to_channels_first(ir))

        return next_vis, next_ir


class DualBranchMambaFusion(nn.Module):
    def __init__(
            self,
            channels,
            hidden=16,
            levels=1,
            depth=4,
            d_state=16,
            expand=2.,
            dropout=0.,
            bias=False,
            **kwargs,
    ):
        super().__init__()
        self.channels = channels
        self.levels = levels
        self.depth = depth
        self.stages = nn.ModuleList([
            InteractionExtractionStage(
                channels=channels,
                hidden=hidden,
                levels=levels,
                d_state=d_state,
                expand=expand,
                dropout=dropout,
                bias=bias,
                **kwargs,
            )
            for _ in range(depth)
        ])
        self.fusion = nn.ModuleList([
            MFF(
                channels=channels,
                d_state=d_state,
                expand=expand,
                dropout=dropout,
            )
            for _ in range(levels)
        ])

    @staticmethod
    def _as_list(x):   #以列表形式输出
        return x if isinstance(x, (list, tuple)) else [x]

    def forward(self, vis, ir, return_features=False):
        single_input = not isinstance(vis, (list, tuple))
        vis_list = list(self._as_list(vis))
        ir_list = list(self._as_list(ir))
        residual_vis = [feat for feat in vis_list]
        residual_ir = [feat for feat in ir_list]

        if len(vis_list) != self.levels or len(ir_list) != self.levels:
            raise ValueError(
                f"Expected {self.levels} feature levels, "
                f"got {len(vis_list)} visible and {len(ir_list)} infrared levels."
            )

        for stage in self.stages:
            vis_list, ir_list = stage(vis_list, ir_list)

        vis_list = [
            vis_feat + res_feat
            for vis_feat, res_feat in zip(vis_list, residual_vis)
        ]
        ir_list = [
            ir_feat + res_feat
            for ir_feat, res_feat in zip(ir_list, residual_ir)
        ]

        fused_list = [
            fusion(vis_feat, ir_feat)
            for fusion, vis_feat, ir_feat in zip(self.fusion, vis_list, ir_list)
        ]

        if return_features:
            if single_input:
                return fused_list[0], vis_list[0], ir_list[0]
            return fused_list, vis_list, ir_list

        return fused_list[0] if single_input else fused_list


class ImageFusionNet(nn.Module):
    def __init__(
            self,
            in_chans=1,
            out_chans=1,
            channels=32,
            hidden=16,
            levels=1,
            depth=4,
            d_state=16,
            expand=2.,
            dropout=0.,
            bias=False,
            **kwargs,
    ):
        super().__init__()
        self.vis_embed = nn.Sequential(
            nn.Conv2d(in_chans, channels, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.ir_embed = nn.Sequential(
            nn.Conv2d(in_chans, channels, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.fusion = DualBranchMambaFusion(
            channels=channels,  # 1
            hidden=hidden,      # 16
            levels=levels,      # 1
            depth=depth,        # 4
            d_state=d_state,    # 16
            expand=expand,      # 2
            dropout=dropout,    # 0
            bias=bias,          # False
            **kwargs,
        )
        self.fuse_head = self._make_head(channels, out_chans)
        self.vis_head = self._make_head(channels, out_chans)
        self.ir_head = self._make_head(channels, out_chans)

    @staticmethod
    def _make_head(channels, out_chans):
        return nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, out_chans, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, image_vis_y, image_ir):
        vis_feat = self.vis_embed(image_vis_y)
        ir_feat = self.ir_embed(image_ir)
        fused_feat, vis_feat, ir_feat = self.fusion(vis_feat, ir_feat, return_features=True)
        fuse = self.fuse_head(fused_feat)
        y = self.vis_head(vis_feat)
        ir = self.ir_head(ir_feat)
        return fuse, y, ir


if __name__ == "__main__":
    model = ImageFusionNet(channels=32, hidden=16, levels=1, depth=2)
    visible = torch.randn(2, 1, 64, 64)
    infrared = torch.randn(2, 1, 64, 64)
    fused, y, ir = model(visible, infrared)
    print(fused.shape, y.shape, ir.shape)
