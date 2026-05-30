#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import torch.nn as nn
import numpy as np


class Embedder:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.create_embedding_fn()

    def create_embedding_fn(self):
        embed_fns = []
        d = self.kwargs['input_dims']
        out_dim = 0
        if self.kwargs['include_input']:
            embed_fns.append(lambda x: x)
            out_dim += d

        max_freq = self.kwargs['max_freq_log2']
        N_freqs = self.kwargs['num_freqs']

        if self.kwargs['log_sampling']:
            freq_bands = 2. ** torch.linspace(0., max_freq, steps=N_freqs)
        else:
            freq_bands = torch.linspace(2. ** 0., 2. ** max_freq, steps=N_freqs)

        for freq in freq_bands:
            for p_fn in self.kwargs['periodic_fns']:
                embed_fns.append(lambda x, p_fn=p_fn, freq=freq: p_fn(x * freq))
                out_dim += d

        self.embed_fns = embed_fns
        self.out_dim = out_dim

    def embed(self, inputs):
        return torch.cat([fn(inputs) for fn in self.embed_fns], -1)

def get_embedder(multires, i=0):
    if i == -1:
        return nn.Identity(), 3
    print("multires:",multires)
    embed_kwargs = {
                'include_input' : True,
                'input_dims' : i,
                'max_freq_log2' : multires-1,
                'num_freqs' : multires,
                'log_sampling' : True,
                'periodic_fns' : [torch.sin, torch.cos],
    }
    
    embedder_obj = Embedder(**embed_kwargs)
    embed = lambda x, eo=embedder_obj : eo.embed(x)
    return embed, embedder_obj.out_dim

def init_linear_weights(m):
    if isinstance(m, nn.Linear):
        if m.weight.shape[0] in [2, 3]:
            nn.init.xavier_normal_(m.weight, 0.1)
        else:
            nn.init.xavier_normal_(m.weight)
        nn.init.constant_(m.bias, 0)

class GTnet_dp(nn.Module):
    def __init__(self, res_pos=6, res_view=12, num_hidden=5, width=64, pos_delta=False, num_moments=4):
        super().__init__()
        pos_delta = True
        self.pos_delta = pos_delta
        self.num_moments = num_moments
        self.embed_pos, self.embed_pos_cnl = get_embedder(res_pos, 3)
        self.embed_view, self.embed_view_cnl = get_embedder(res_view, 3)
        in_cnl = self.embed_pos_cnl + self.embed_view_cnl + 19  # 7 for scales and rotations 原本是7
        # 这里是84+7=91  我加上sh后变为139 所以加7变为
        # print(in_cnl)
        ##
        # print("num_hidden", num_hidden)
        hiddens = []
        for i in range(num_hidden):
            hiddens.extend([
                nn.Linear(width, width),
                nn.LayerNorm(width),  # 添加层归一化
                nn.GELU()  # 替换ReLU为GELU
            ])

        self.linears = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_cnl, width),
                nn.LayerNorm(width),
                nn.GELU()
            )]
        ).to("cuda")
        self.linears.extend([nn.Sequential(*hiddens)])

        if not pos_delta:  # Defocus
            self.s = nn.Linear(width, 3).to("cuda")
            self.r = nn.Linear(width, 4).to("cuda")
        else:  # Motion
            self.s = nn.Linear(width, 3 * (num_moments + 1)).to("cuda")
            self.r = nn.Linear(width, 4 * (num_moments + 1)).to("cuda")
            self.p = nn.Linear(width, 3 * num_moments).to("cuda")
            self.sh = nn.Linear(width, 12 * (num_moments + 1)).to("cuda")

        self.linears.apply(init_linear_weights)
        self.s.apply(init_linear_weights)
        self.r.apply(init_linear_weights)
        self.sh.apply(init_linear_weights)
        if pos_delta:
            self.p.apply(init_linear_weights)

    def forward(self, pos, scales, rotations, viewdirs, sh):
        pos_delta = None
        # print("pos:",pos.shape)#torch.Size([9944, 3])
        # print("scales:",scales.shape)#torch.Size([9944, 3])
        # print("rotations:",rotations.shape)# torch.Size([9944, 4])
        # print("viewdirs:",viewdirs.shape)#torch.Size([9944, 3])
        pos = self.embed_pos(pos)
        viewdirs = self.embed_view(viewdirs)
        # print("_pos:",pos.shape)# torch.Size([9944, 21])
        # print("_viewdirs:",viewdirs.shape)#torch.Size([9944, 63])
        ###这里呢以前我写的固定数值，以前是9944，后来发现又10925 所以改为自己取第一个size的第一个数字
        shs_flattened = sh.view(sh.shape[0], -1)


        # 拼接其他参数
        x = torch.cat([pos, viewdirs, scales, rotations, shs_flattened], dim=-1)  # torch.Size([9944, 91])

        # 加了sh后变为额torch.Size([9944, 139])
        # print(x.shape)
        x1 = self.linears(x)  # torch.Size([9944, 64])

        scales_delta = self.s(x1)  # torch.Size([9944, 15])

        rotations_delta = self.r(x1)

        if self.pos_delta:
            pos_delta = self.p(x1)
        sh_delta = self.sh(x1)  ##增加：调整球谐函数

        return scales_delta, rotations_delta, pos_delta, sh_delta


class ResBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(width, width),  # 第一线性层
            nn.LayerNorm(width),  # 层归一化
            nn.GELU(),  # 激活
            nn.Linear(width, width),  # 第二线性层
            nn.LayerNorm(width)  # 最终归一化
        )

    def forward(self, x):
        return x + self.block(x)  # 残差连接

##通道注意力
class ChannelAttention(nn.Module):
    def __init__(self, channel, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction),
            nn.GELU(),
            nn.Linear(channel // reduction, channel),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.fc(x)
        return x * y  # 通道级加权



class GTnet(nn.Module):
    def __init__(self, res_pos=6, res_view=12, num_hidden=5, width=64, pos_delta=True, num_moments=4):
        super().__init__()
        pos_delta = True
        self.pos_delta = pos_delta
        self.num_moments = num_moments
        self.embed_pos, self.embed_pos_cnl = get_embedder(res_pos, 3)
        self.embed_view, self.embed_view_cnl = get_embedder(res_view, 3)
        in_cnl = self.embed_pos_cnl + self.embed_view_cnl + 19 # 7 for scales and rotations 原本是7         #这里是84+7=91  我加上sh后变为139 所以加7变为
        #原始hiddens
        # hiddens = [nn.Linear(width, width) if i % 2 == 0 else nn.GELU()
        #             for i in range(( num_hidden - 1) * 2)]

        # 构建带残差的隐藏层
        # hiddens = []
        # for _ in range(num_hidden - 1):  # 假设原(num_hidden-1)*2层改为残差块
        #     hiddens.append(ResBlock(width))
        #     hiddens.append(nn.GELU())  # 块间激活

        # 通道注意力
        hiddens = []
        for i in range((num_hidden - 1) * 2):
            if i % 2 == 0:
                hiddens.append(nn.Linear(width, width))
                hiddens.append(ChannelAttention(width))  # 每层后接注意力
            else:
                hiddens.append(nn.GELU())


        self.linears = nn.Sequential(
                nn.Linear(in_cnl, width),
                nn.LayerNorm(width),  # 添加层归一化
                nn.GELU(),
                *hiddens,
                ChannelAttention(width)  # 最后再加一层通道注意力
        ).to("cuda")

        if not pos_delta:   # Defocus
            self.s = nn.Linear(width, 3).to("cuda")
            self.r = nn.Linear(width, 4).to("cuda")
        else:   # Motion
            self.s = nn.Linear(width, 3*(num_moments + 1)).to("cuda")
            self.r = nn.Linear(width, 4*(num_moments + 1)).to("cuda")
            self.p = nn.Linear(width, 3*num_moments).to("cuda")
            self.sh = nn.Linear(width, 12 * (num_moments+1)).to("cuda")

        self.linears.apply(init_linear_weights)
        self.s.apply(init_linear_weights)
        self.r.apply(init_linear_weights)

        if pos_delta:
            self.p.apply(init_linear_weights)
            self.sh.apply(init_linear_weights)
            
    def forward(self, pos, scales, rotations, viewdirs,sh):
        pos_delta = None
        # print("pos:",pos.shape)#torch.Size([9944, 3])
        # print("scales:",scales.shape)#torch.Size([9944, 3])
        # print("rotations:",rotations.shape)# torch.Size([9944, 4])
        # print("viewdirs:",viewdirs.shape)#torch.Size([9944, 3])
        pos = self.embed_pos(pos)
        viewdirs = self.embed_view(viewdirs)
       # print("_pos:",pos.shape)# torch.Size([9944, 21])
        #print("_viewdirs:",viewdirs.shape)#torch.Size([9944, 63])
        ###这里呢以前我写的固定数值，以前是9944，后来发现又10925 所以改为自己取第一个size的第一个数字
        shs_flattened = sh.view(sh.shape[0], -1)
        x = torch.cat([pos, viewdirs, scales, rotations,shs_flattened], dim=-1)#torch.Size([9944, 91])
        #加了sh后变为额torch.Size([9944, 139])
        #print(x.shape)
        x1 = self.linears(x)#torch.Size([9944, 64])

        scales_delta = self.s(x1)#torch.Size([9944, 15])

        rotations_delta = self.r(x1)

        if self.pos_delta:
            pos_delta = self.p(x1)
        sh_delta = self.sh(x1)##增加：调整球谐函数

        return scales_delta, rotations_delta, pos_delta,sh_delta




class GTnet_origin(nn.Module):
    def __init__(self, res_pos=3, res_view=10, num_hidden=3, width=64, pos_delta=True, num_moments=4):
        super().__init__()
        self.pos_delta = pos_delta
        self.num_moments = num_moments

        self.embed_pos, self.embed_pos_cnl = get_embedder(res_pos, 3)
        self.embed_view, self.embed_view_cnl = get_embedder(res_view, 3)
        in_cnl = self.embed_pos_cnl + self.embed_view_cnl + 7  # 7 for scales and rotations 原本是7
        # 这里是84+7=91  我加上sh后变为139 所以加7变为
        # print(in_cnl)
        hiddens = [nn.Linear(width, width) if i % 2 == 0 else nn.ReLU()
                   for i in range((num_hidden - 1) * 2)]

        self.linears = nn.Sequential(
            nn.Linear(in_cnl, width),
            nn.ReLU(),
            *hiddens,
        ).to("cuda")

        if not pos_delta:  # Defocus
            self.s = nn.Linear(width, 3).to("cuda")
            self.r = nn.Linear(width, 4).to("cuda")
        else:  # Motion
            self.s = nn.Linear(width, 3 * (num_moments + 1)).to("cuda")
            self.r = nn.Linear(width, 4 * (num_moments + 1)).to("cuda")
            self.p = nn.Linear(width, 3 * num_moments).to("cuda")
            #self.sh = nn.Linear(width, 48 * (num_moments + 1)).to("cuda")

        self.linears.apply(init_linear_weights)
        self.s.apply(init_linear_weights)
        self.r.apply(init_linear_weights)
        if pos_delta:
            self.p.apply(init_linear_weights)

    def forward(self, pos, scales, rotations, viewdirs):
        pos_delta = None
        # print("pos:",pos.shape)#torch.Size([9944, 3])
        # print("scales:",scales.shape)#torch.Size([9944, 3])
        # print("rotations:",rotations.shape)# torch.Size([9944, 4])
        # print("viewdirs:",viewdirs.shape)#torch.Size([9944, 3])
        pos = self.embed_pos(pos)
        viewdirs = self.embed_view(viewdirs)
        # print("_pos:",pos.shape)# torch.Size([9944, 21])
        # print("_viewdirs:",viewdirs.shape)#torch.Size([9944, 63])
        ###这里呢以前我写的固定数值，以前是9944，后来发现又10925 所以改为自己取第一个size的第一个数字
        #shs_flattened = sh.view(sh.shape[0], -1)
        x = torch.cat([pos, viewdirs, scales, rotations], dim=-1)  # torch.Size([9944, 91])
        # 加了sh后变为额torch.Size([9944, 139])
        # print(x.shape)
        x1 = self.linears(x)  # torch.Size([9944, 64])

        scales_delta = self.s(x1)  # torch.Size([9944, 15])

        rotations_delta = self.r(x1)

        if self.pos_delta:
            pos_delta = self.p(x1)
        #sh_delta = self.sh(x1)

        return scales_delta, rotations_delta, pos_delta




######全局特征提取+通道
# class ChannelAttention(nn.Module):
#     def __init__(self, channel, reduction=4):
#         super().__init__()
#         self.gap = nn.AdaptiveAvgPool1d(1)  # 全局平均池化
#         self.fc = nn.Sequential(
#             nn.Linear(channel, channel // reduction),
#             nn.GELU(),
#             nn.Linear(channel // reduction, channel),
#             nn.Sigmoid()
#         )

#     def forward(self, x):
#         # 输入x形状: [B, C]
#         y = self.gap(x.unsqueeze(-1)).squeeze(-1)  # [B, C]
#         y = self.fc(y)
#         return x * y
    
class ResidualBlock(nn.Module):
    def __init__(self, width, reduction=4):
        super().__init__()
        self.linear = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.attn = ChannelAttention(width, reduction)
        self.act = nn.GELU()

    def forward(self, x):
        residual = x
        x = self.linear(x)
        x = self.norm(x)
        x = self.attn(x)
        x = self.act(x)
        return residual + x


class GTnet_channel_res(nn.Module):
    def __init__(self, res_pos=6, res_view=12, num_hidden=5, width=64, pos_delta=True, num_moments=4):
        super().__init__()
        pos_delta = True
        self.pos_delta = pos_delta
        self.num_moments = num_moments
        self.embed_pos, self.embed_pos_cnl = get_embedder(res_pos, 3)
        self.embed_view, self.embed_view_cnl = get_embedder(res_view, 3)
        in_cnl = self.embed_pos_cnl + self.embed_view_cnl + 19  # 输入通道计算

        # 构建残差块序列
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(width) for _ in range(num_hidden)]
        )

        # 输入处理
        self.input_proj = nn.Sequential(
            nn.Linear(in_cnl, width),
            nn.LayerNorm(width),
            nn.GELU()
        )

        # 输出头
        if not pos_delta:
            self.s = nn.Linear(width, 3)
            self.r = nn.Linear(width, 4)
        else:
            self.s = nn.Linear(width, 3 * (num_moments + 1))
            self.r = nn.Linear(width, 4 * (num_moments + 1))
            self.p = nn.Linear(width, 3 * num_moments)
            self.sh = nn.Linear(width, 12 * (num_moments + 1))

        # 初始化
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)  # 使用 Xavier Normal 初始化
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, pos, scales, rotations, viewdirs, sh):
        pos = self.embed_pos(pos)
        viewdirs = self.embed_view(viewdirs)
        shs_flattened = sh.view(sh.shape[0], -1)

        # 输入处理
        x = torch.cat([pos, viewdirs, scales, rotations, shs_flattened], dim=-1)
        x = self.input_proj(x)

        # 特征提取
        x = self.res_blocks(x)

        # 输出预测
        scales_delta = self.s(x)
        rotations_delta = self.r(x)
        pos_delta = self.p(x) if self.pos_delta else None
        sh_delta = self.sh(x)

        return scales_delta, rotations_delta, pos_delta, sh_delta



###多头+通道


class GlobalAttention(nn.Module):
    def __init__(self, width, num_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=width, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        # x 形状: [B, L, C]
        attn_output, _ = self.attn(x, x, x)  # 自注意力
        return self.norm(x + attn_output)  # 残差连接 + 归一化


class ResidualBlock_global(nn.Module):
    def __init__(self, width, reduction=4, num_heads=4):
        super().__init__()
        self.linear = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.global_attn = GlobalAttention(width, num_heads)  # 全局注意力
        self.channel_attn = ChannelAttention(width, reduction)  # 通道注意力
        self.act = nn.GELU()

    def forward(self, x):
        residual = x
        x = self.linear(x)
        x = self.norm1(x)

        x = self.global_attn(x.unsqueeze(1)).squeeze(1)  # 应用全局注意力
        x = self.channel_attn(x)  # 应用通道注意力
        x = self.act(x)

        return self.norm2(residual + x)  # 残差连接 + 归一化

class GTnet_channel_res_glo(nn.Module):
    def __init__(self, res_pos=6, res_view=12, num_hidden=5, width=64, pos_delta=True, num_moments=4):
        super().__init__()
        self.pos_delta = pos_delta
        self.num_moments = num_moments
        self.embed_pos, self.embed_pos_cnl = get_embedder(res_pos, 3)
        self.embed_view, self.embed_view_cnl = get_embedder(res_view, 3)
        in_cnl = self.embed_pos_cnl + self.embed_view_cnl + 19  # 输入通道计算

        # 构建增强的残差块序列（包含全局 & 通道注意力）
        self.res_blocks = nn.Sequential(
            *[ResidualBlock_global(width, num_heads=4) for _ in range(num_hidden)]
        )

        # 输入投影
        self.input_proj = nn.Sequential(
            nn.Linear(in_cnl, width),
            nn.LayerNorm(width),
            nn.GELU()
        )

        # 输出层
        if not pos_delta:
            self.s = nn.Linear(width, 3)
            self.r = nn.Linear(width, 4)
        else:
            self.s = nn.Linear(width, 3 * (num_moments + 1))
            self.r = nn.Linear(width, 4 * (num_moments + 1))
            self.p = nn.Linear(width, 3 * num_moments)
            self.sh = nn.Linear(width, 12 * (num_moments + 1))

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, pos, scales, rotations, viewdirs, sh):
        pos = self.embed_pos(pos)
        viewdirs = self.embed_view(viewdirs)
        shs_flattened = sh.view(sh.shape[0], -1)

        x = torch.cat([pos, viewdirs, scales, rotations, shs_flattened], dim=-1)
        x = self.input_proj(x)

        x = self.res_blocks(x)  # 经过增强残差块

        scales_delta = self.s(x)
        rotations_delta = self.r(x)
        pos_delta = self.p(x) if self.pos_delta else None
        sh_delta = self.sh(x)

        return scales_delta, rotations_delta, pos_delta, sh_delta

