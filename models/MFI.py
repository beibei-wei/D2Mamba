import torch
from torch import nn

"""
早期的特征交互
"""
class CrossModalInteraction(nn.Module):
    def __init__(self, channels=1, hidden=16, levels=1):
        super().__init__()

        # levels 表示输入特征的层数/尺度数
        # vis_list 和 ir_list 中分别有 3 个不同层级的特征图
        self.levels = levels

        # 为每一个层级构建一个独立的交互模块
        # 每个模块用于学习当前层级下可见光特征和红外特征之间的交互权重
        self.blocks = nn.ModuleList([
            nn.Sequential(
                # 将可见光特征和红外特征在通道维度拼接
                # 输入通道数为 channels * 2
                # 输出 hidden 个中间特征通道
                nn.Conv2d(channels * 2, hidden, kernel_size=3, stride=1, padding=1),

                # 使用 LeakyReLU 激活函数，引入非线性表达能力
                nn.LeakyReLU(0.2, inplace=True),

                # 将 hidden 通道映射回 channels * 2
                # 分别生成可见光分支和红外分支的门控权重
                nn.Conv2d(hidden, channels * 2, kernel_size=1),

                # Sigmoid 将权重限制在 0 到 1 之间
                # 表示另一模态特征对当前模态的贡献程度
                nn.Sigmoid()
            )
            for _ in range(levels)
        ])

    def forward(self, vis_list, ir_list):
        new_vis = []  # 用于存储增强后的可见光特征
        new_ir = []   # 用于存储增强后的红外特征
        # 同时遍历每一层级的可见光特征和红外特征
        for i, (vis, ir) in enumerate(zip(vis_list, ir_list)):
            # 将当前层级的可见光特征和红外特征沿通道维度拼接 然后输入对应层级的交互模块，生成门控权重
            gate = self.blocks[i](torch.cat([vis, ir], dim=1))
            # 将生成的 gate 按通道一分为二
            # gate_vis 用于控制红外特征对可见光特征的增强程度
            # gate_ir 用于控制可见光特征对红外特征的增强程度
            gate_vis, gate_ir = torch.chunk(gate, chunks=2, dim=1)
            # 可见光特征增强：
            # 在原始可见光特征的基础上，引入经过 gate_vis 加权后的红外特征
            vis_enhanced = vis + gate_vis * ir
            # 红外特征增强：
            # 在原始红外特征的基础上，引入经过 gate_ir 加权后的可见光特征
            ir_enhanced = ir + gate_ir * vis
            # 保存当前层级增强后的可见光特征
            new_vis.append(vis_enhanced)
            # 保存当前层级增强后的红外特征
            new_ir.append(ir_enhanced)
        # 返回增强后的多层级可见光特征和红外特征
        return new_vis, new_ir
