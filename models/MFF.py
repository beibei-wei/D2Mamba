import torch
from torch import nn

if __package__:
    from .DDFE import SSM2D
else:
    from DDFE import SSM2D


class MFF(nn.Module):
    """Feature fusion with a global base branch and local detail branch."""

    def __init__(self, channels, d_state=16, expand=2., dropout=0.):
        super().__init__()
        inner_channels = int(channels * expand)

        # Base branch: keep visible and infrared features separate at the
        # input, then let SSM learn their global interaction.
        self.base_proj = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.base_ssm_in = nn.Conv2d(channels, inner_channels, kernel_size=1, bias=False)
        self.base_ssm = SSM2D(
            d_model=channels,
            d_state=d_state,
            expand=expand,
            dropout=dropout,
        )
        self.base_norm = nn.LayerNorm(inner_channels)
        self.base_project = nn.Linear(inner_channels, channels)

        # Detail branch: use only the absolute cross-modal difference for
        # local edges, textures, and complementary target responses.
        self.detail = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1,
                      groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

        # Learn the final combination of global base and local detail
        # features instead of repeatedly adding residual branches.
        self.merge = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.merge2 = nn.Sequential(
            nn.Conv2d(channels * 4, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, vis, ir):
        difference = torch.abs(vis - ir)

        # Global base fusion through joint visible/infrared SSM processing.
        base = self.base_proj(torch.cat([vis, ir], dim=1))
        base_ssm = self.base_ssm(self.base_ssm_in(base))
        base_ssm = self.base_norm(base_ssm)
        base_ssm = self.base_project(base_ssm)
        base_feat = base_ssm.permute(0, 3, 1, 2).contiguous()

        # Local complementary detail extraction.
        detail_feat = self.detail(difference)

        # Feature-space fusion; no raw-image shortcut and no repeated
        # residual additions inside MFF.
        #return self.merge(torch.cat([base_feat, detail_feat], dim=1))
        return self.merge2(torch.cat([base_feat, detail_feat,vis,ir], dim=1))
