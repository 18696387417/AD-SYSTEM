from collections import OrderedDict
import math
from typing import Callable, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .utils import to_2tuple
import numpy as np


class LayerNormFp32(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16 (by casting to float32 and back)."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        x = F.layer_norm(x.to(torch.float32), self.normalized_shape, self.weight, self.bias, self.eps)
        return x.to(orig_type)

# 层归一化       在混合精度训练中，保持 LayerNorm 输出与输入的数据类型一致
class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm (with cast back to input dtype)."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x.to(orig_type)


class QuickGELU(nn.Module):
    # NOTE This is slower than nn.GELU or nn.SiLU and uses more GPU memory
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)

# 残差连接增强技术 ：
# 动态调节残差贡献，避免梯度异常。
# 轻量级且即插即用，无需改变网络主干结构。
# 对小 batch 或变长输入友好，替代 BatchNorm 的场景
class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5, inplace=False):
        super().__init__()
        self.inplace = inplace  # 是否原地操作（节省内存）
        self.gamma = nn.Parameter(init_values * torch.ones(dim))    # 可学习的缩放参数

    def forward(self, x):
        return x.mul_(self.gamma) if self.inplace else x * self.gamma

# 随机丢弃部分图像分块（除分类标记 CLS token 外），作为正则化手段，防止过拟合
class PatchDropout(nn.Module):
    """
    https://arxiv.org/abs/2212.00794
    """

    def __init__(self, prob, exclude_first_token=True):
        super().__init__()
        assert 0 <= prob < 1.   # # 丢弃概率必须在 [0, 1) 范围内
        self.prob = prob
        self.exclude_first_token = exclude_first_token  # 是否排除 CLS token

    def forward(self, x):
        if not self.training or self.prob == 0.:        # 仅在训练时生效
            return x

        if self.exclude_first_token:
            cls_tokens, x = x[:, :1], x[:, 1:]      #  分离 CLS token 和图像分块
        else:
            cls_tokens = torch.jit.annotate(torch.Tensor, x[:, :1])     # 占位（不实际排除）

        batch = x.size()[0]         #  # 批次大小
        num_tokens = x.size()[1]      # 当前批次中的分块数量（不含 CLS token）

        batch_indices = torch.arange(batch)
        batch_indices = batch_indices[..., None]         # 形状: [batch, 1]

        keep_prob = 1 - self.prob    # 保留概率
        num_patches_keep = max(1, int(num_tokens * keep_prob))  # 至少保留 1 个分块

        rand = torch.randn(batch, num_tokens)   # 为每个分块生成随机噪声
        patch_indices_keep = rand.topk(num_patches_keep, dim=-1).indices     # 选择保留的分块索引

        x = x[batch_indices, patch_indices_keep]    # 仅保留选中的分块

        if self.exclude_first_token:
            x = torch.cat((cls_tokens, x), dim=1)   # 将 CLS token 拼回

        return x


class Attention(nn.Module):
    def __init__(
            self,
            dim,
            num_heads=8,
            qkv_bias=True,          # 是否为 QKV 投影添加偏置项
            scaled_cosine=False,    # 是否使用缩放余弦注意力（否则用标准的缩放点积注意力）
            scale_heads=False,      # 是否对每个注意力头单独缩放
            logit_scale_max=math.log(1. / 0.01),    # 缩放余弦注意力中 logit_scale 的最大值（防止数值不稳定）
            attn_drop=0.,
            proj_drop=0.
    ):
        super().__init__()
        self.scaled_cosine = scaled_cosine
        self.scale_heads = scale_heads
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads    # 每个头的维度（如 512//8=64）
        self.scale = self.head_dim ** -0.5      # 缩放因子（ 标准注意力中的 1/sqrt(d_k) )
        self.logit_scale_max = logit_scale_max

    # 使用单个权重矩阵实现 QKV 投影（高效，类似 torch.nn.MultiheadAttention）
        # keeping in_proj in this form (instead of nn.Linear) to match weight scheme of original
        self.in_proj_weight = nn.Parameter(torch.randn((dim * 3, dim)) * self.scale)
        if qkv_bias:
            self.in_proj_bias = nn.Parameter(torch.zeros(dim * 3))  # 偏置项
        else:
            self.in_proj_bias = None

        if self.scaled_cosine:
            # 初始化 logit_scale，形状为 (num_heads, 1, 1)，初始值为 log(10)
            self.logit_scale = nn.Parameter(torch.log(10 * torch.ones((num_heads, 1, 1))))
        else:
            self.logit_scale = None

        self.attn_drop = nn.Dropout(attn_drop)      # 在Softmax 后的注意力权重上应用 Dropout，防止过拟合

        if self.scale_heads:
            # 初始化 head_scale，形状为 (num_heads, 1, 1)，初始值为 1
            self.head_scale = nn.Parameter(torch.ones((num_heads, 1, 1)))
        else:
            self.head_scale = None
        self.out_proj = nn.Linear(dim, dim)     # 输出投影，将多头结果合并回 dim 维度
        self.out_drop = nn.Dropout(proj_drop)    # 输出后的 dropout

    def forward(self, x, attn_mask: Optional[torch.Tensor] = None):
        L, N, C = x.shape
        # 通过单个矩阵乘法（F.linear）同时计算 Q、K、V  ；  in_proj_weight：(3*C, C) ，  in_proj_bias：(3*C,)      输出形状：(L, N, 3*C)
        q, k, v = F.linear(x, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)  # chunk(3, dim=-1)：沿最后一个维度（dim=-1）拆分为 3 份，得到 q, k, v，形状均为 (L, N, C)

        # 调整 QKV 形状以支持多头注意力
        # 将 (L, N, C) 重塑为 (L, N*num_heads, head_dim)，其中 head_dim = C // num_heads   交换维度 0 和 1，得到 (N*num_heads, L, head_dim)
        q = q.contiguous().view(L, N * self.num_heads, -1).transpose(0, 1)
        k = k.contiguous().view(L, N * self.num_heads, -1).transpose(0, 1)
        v = v.contiguous().view(L, N * self.num_heads, -1).transpose(0, 1)

        # 缩放余弦注意力
        if self.logit_scale is not None:
            # F.normalize(q, dim=-1)：对 Q 和 K 的最后一维（head_dim）做 L2 归一化
            # torch.bmm：计算归一化后的 Q 和 K 的点积，得到余弦相似度矩阵，形状为 (N*num_heads, L, L)
            attn = torch.bmm(F.normalize(q, dim=-1), F.normalize(k, dim=-1).transpose(-1, -2))
            # 从 self.logit_scale（形状 (num_heads, 1, 1)）中获取可学习的缩放因子   通过 torch.clamp 限制其最大值（避免数值不稳定），再取指数得到实际缩放值
            logit_scale = torch.clamp(self.logit_scale, max=self.logit_scale_max).exp()
            # 将 attn 临时调整为 (N, num_heads, L, L)，乘以 logit_scale 后恢复为 (N*num_heads, L, L)
            attn = attn.view(N, self.num_heads, L, L) * logit_scale
            attn = attn.view(-1, L, L)
        #  标准缩放点积注意力
        else:
            q = q * self.scale      # 缩放 Q，防止点积过大导致 softmax 梯度消失
            attn = torch.bmm(q, k.transpose(-1, -2))    # (N*num_heads, L, L)

        if attn_mask is not None:
            # 如果 attn_mask 是布尔类型（True 表示需要掩码的位置），将其转换为数值掩码（-inf 填充）   将掩码加到注意力分数上，使被掩码的位置在 softmax 后权重为 0
            if attn_mask.dtype == torch.bool:
                new_attn_mask = torch.zeros_like(attn_mask, dtype=q.dtype)
                new_attn_mask.masked_fill_(attn_mask, float("-inf"))
                attn_mask = new_attn_mask
            attn += attn_mask

        attn = attn.softmax(dim=-1)     # 对最后一个维度（L）做 softmax   对每个查询（query）的位置，沿序列长度维度归一化注意力分数
        attn = self.attn_drop(attn)     # 应用 dropout   随机置零部分注意力权重，增强泛化性

        # 计算加权和并调整形状
        x = torch.bmm(attn, v)      # 用注意力权重对 V 加权求和，输出形状 (N*num_heads, L, head_dim)
        if self.head_scale is not None: # 对每个头的输出单独缩放（通过 view 调整形状后相乘）
            x = x.view(N, self.num_heads, L, C) * self.head_scale
            x = x.view(-1, L, C)
        x = x.transpose(0, 1).reshape(L, N, C)  # (N*num_heads, L, head_dim)  --》 (L, N, C)

        x = self.out_proj(x)    # 投影回原始维度 (L, N, C)
        x = self.out_drop(x)    # dropout   正则化
        return x


class AttentionalPooler(nn.Module):
    def __init__(
            self,
            d_model: int,           # D：输出维度（也是查询向量的维度）
            context_dim: int,       # 输入上下文维度（通常是 Transformer 的隐藏层维度）
            n_head: int = 8,
            n_queries: int = 256,       # 可学习的查询向量数量
            norm_layer: Callable = LayerNorm
    ):
        super().__init__()
        self.query = nn.Parameter(torch.randn(n_queries, d_model))      # 可学习的查询向量
        self.attn = nn.MultiheadAttention(d_model, n_head, kdim=context_dim, vdim=context_dim)  # 输入键/值的维度为 context_dim
        self.ln_q = norm_layer(d_model)         #  对查询向量归一化
        self.ln_k = norm_layer(context_dim)      # 对输入键/值归一化

    def forward(self, x: torch.Tensor):
        x = self.ln_k(x).permute(1, 0, 2)  # NLD -> LND
        N = x.shape[1]
        q = self.ln_q(self.query)       # 归一化查询向量: (n_queries, d_model)
        # 重复查询向量以匹配批次维度
        out = self.attn(self._repeat(q, N), x, x, need_weights=False)[0]    # 输出形状: (L, N, d_model)
        return out.permute(1, 0, 2)  # LND -> NLD

    # 将查询向量沿批次维度复制 N 次，确保每个样本的查询向量独立参与注意力计算。
    def _repeat(self, query, N: int):
        return query.unsqueeze(1).repeat(1, N, 1)   # (n_queries, d_model) -> (n_queries, N, d_model)

# 通用的残差注意力块  支持自注意力和交叉注意力 ，并集成了 LayerScale 和 可选的归一化层
class ResidualAttentionBlock(nn.Module):
    def __init__(
            self,
            d_model: int,
            n_head: int,
            mlp_ratio: float = 4.0,
            ls_init_value: float = None,    #  LayerScale 初始值（如 1e-4）
            act_layer: Callable = nn.GELU,
            norm_layer: Callable = LayerNorm,
            is_cross_attention: bool = False,   # 是否启用交叉注意力
            idx: int = 12,                   # 块的索引（可能用于调试或动态权重）
    ):
        super().__init__()

        self.idx = idx      # 保存索引（备用）

        # 1. 注意力部分
        self.ln_1 = norm_layer(d_model)     # 归一化 Q
        self.attn = nn.MultiheadAttention(d_model, n_head)   # 多头注意力
        self.ls_1 = LayerScale(d_model, ls_init_value) if ls_init_value is not None else nn.Identity()  # ls_init_value非 None，使用 LayerScale（可学习的残差权重）；否则用 nn.Identity() 跳过
        if is_cross_attention:              # 如果是交叉注意力，额外归一化 K 和 V
            self.ln_1_kv = norm_layer(d_model)

        # 2. MLP 部分
        self.ln_2 = norm_layer(d_model)         # 归一化输入
        mlp_width = int(d_model * mlp_ratio)     # MLP 隐藏层维度
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, mlp_width)),    # 升维
            ("gelu", act_layer()),                      # 激活
            ("c_proj", nn.Linear(mlp_width, d_model))   # 降维
        ]))
        self.ls_2 = LayerScale(d_model, ls_init_value) if ls_init_value is not None else nn.Identity()

    def attention(
            self,
            q_x: torch.Tensor,                        # Query 输入
            k_x: Optional[torch.Tensor] = None,     # Key 输入（交叉注意力时使用）
            v_x: Optional[torch.Tensor] = None,     # Value 输入（交叉注意力时使用）
            attn_mask: Optional[torch.Tensor] = None,   # 注意力掩码
    ):
        # 默认情况下，K 和 V 等于 Q（自注意力） ， 否则来自外部输入（交叉注意力）
        k_x = k_x if k_x is not None else q_x
        v_x = v_x if v_x is not None else q_x

        # 处理 attn_mask 的数据类型
        attn_mask = attn_mask.to(q_x.dtype) if attn_mask is not None else None
        # 计算注意力，返回输出和注意力权重
        return self.attn(
            q_x, k_x, v_x, need_weights=True, attn_mask=attn_mask
        )

    def forward(
            self,
            q_x: torch.Tensor,
            k_x: Optional[torch.Tensor] = None,
            v_x: Optional[torch.Tensor] = None,
            attn_mask: Optional[torch.Tensor] = None,
    ):
        # 如果是交叉注意力，归一化 K 和 V
        k_x = self.ln_1_kv(k_x) if hasattr(self, "ln_1_kv") and k_x is not None else None
        v_x = self.ln_1_kv(v_x) if hasattr(self, "ln_1_kv") and v_x is not None else None

        # 1. 注意力分支
        tmp, attn = self.attention(q_x=self.ln_1(q_x), k_x=k_x, v_x=v_x, attn_mask=attn_mask)
        x = q_x + self.ls_1(tmp)    # 残差连接 + LayerScale

        # 2. MLP 分支      残差连接 + LayerScale
        x = x + self.ls_2(self.mlp(self.ln_2(x)))

        return x, attn



class Transformer(nn.Module):
    def __init__(
            self,
            width: int,     # 模型嵌入维度
            layers: int,    # 残差注意力块的数量
            heads: int,     #
            mlp_ratio: float = 4.0,
            ls_init_value: float = None,    # LayerScale的初始值
            act_layer: Callable = nn.GELU,
            norm_layer: Callable = LayerNorm,
    ):
        super().__init__()
        self.width = width
        self.layers = layers
        self.grad_checkpointing = False

        self.resblocks = nn.ModuleList([    # layers 个残差注意力块
            ResidualAttentionBlock(
                width, heads, mlp_ratio, ls_init_value=ls_init_value, act_layer=act_layer, norm_layer=norm_layer,
                idx=idx)
            for idx in range(layers)
        ])

    # 获取模型中权重的数据类型（从第一个残差块的MLP层获取）
    def get_cast_dtype(self) -> torch.dtype:
        return self.resblocks[0].mlp.c_fc.weight.dtype

    # 返回输出 x 和 指定层的特征
    def forward(self, x: torch.Tensor, out_layers: list = [3, 6, 9],
                attn_mask: Optional[torch.Tensor] = None):
        idx = 0
        out_tokens = []
        for r in self.resblocks:
            idx += 1
            if self.grad_checkpointing and not torch.jit.is_scripting():    # 如果启用梯度检查点，使用checkpoint函数节省显存
                # TODO: handle kwargs https://github.com/pytorch/pytorch/issues/79887#issuecomment-1161758372
                x = checkpoint(r, x, None, None, attn_mask)
            else:   # 否则正常前向传播，并收集指定层的输出
                x, attn_tmp = r(x, attn_mask=attn_mask)
                if idx in out_layers:
                    out_tokens.append(x)
        return x, out_tokens



class VisionTransformer(nn.Module):
    output_tokens: torch.jit.Final[bool]

    def __init__(
            self,
            image_size: int,
            patch_size: int,
            width: int,         # Transformer 的隐藏层维度（如 768）
            layers: int,        # Transformer 编码器层的堆叠数量（如 12）
            heads: int,
            mlp_ratio: float,
            ls_init_value: float = None,        # LayerScale 的初始值（如 1e-5），若为 None 则禁用 LayerScale
            global_average_pool: bool = False,  # 是否使用全局平均池化（GAP）替代默认的 [CLS] token 池化
            attentional_pool: bool = False,     # 是否启用注意力池化
            n_queries: int = 256,               # 注意力池化中的查询向量数量（类似可学习的 [CLS] token）
            attn_pooler_heads: int = 8,
            output_dim: int = 512,
            patch_dropout: float = 0.,
            input_patchnorm: bool = False,      # 是否在输入分块后应用 LayerNorm层归一化（而非直接线性投影）
            act_layer: Callable = nn.GELU,
            norm_layer: Callable = LayerNorm,
            output_tokens: bool = False,        # 是否输出所有 patch token（用于局部任务，如目标检测）
    ):
        super().__init__()
        self.output_tokens = output_tokens
        image_height, image_width = self.image_size = to_2tuple(image_size)
        patch_height, patch_width = self.patch_size = to_2tuple(patch_size)
        self.grid_size = (image_height // patch_height, image_width // patch_width)
        self.output_dim = output_dim

        # whether to layernorm each patch, as done in dual patchnorm paper - https://arxiv.org/abs/2302.01327v1
        self.input_patchnorm = input_patchnorm

        if input_patchnorm:
            patch_input_dim = patch_height * patch_width * 3
            self.patchnorm_pre_ln = LayerNorm(patch_input_dim)
            self.conv1 = nn.Linear(patch_input_dim, width)      # 将归一化后的分块特征从 patch_input_dim 映射到 width（即 Transformer 的嵌入维度，如 768）
        else:
            self.patchnorm_pre_ln = nn.Identity()   # 空操作， 跳过归一化
            self.conv1 = nn.Conv2d(in_channels=3, out_channels=width, kernel_size=patch_size, stride=patch_size,
                                   bias=False)

        # class embeddings and positional embeddings
        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn(self.grid_size[0] * self.grid_size[1] + 1, width)) # 可学习的位置嵌入矩阵（形状 [num_patches + 1, width]）。

        # setting a patch_dropout of 0. would mean it is disabled and this function would be the identity fn
        self.patch_dropout = PatchDropout(patch_dropout) if patch_dropout > 0. else nn.Identity()

        self.ln_pre = norm_layer(width)

        self.transformer = Transformer(
            width,
            layers,
            heads,
            mlp_ratio,
            ls_init_value=ls_init_value,
            act_layer=act_layer,
            norm_layer=norm_layer,
        )

        self.global_average_pool = global_average_pool
        # 注意力池化（可选）
        if attentional_pool:
            self.attn_pool = AttentionalPooler(output_dim, width, n_head=attn_pooler_heads, n_queries=n_queries)
            self.ln_post = norm_layer(output_dim)
            self.proj = nn.Parameter(scale * torch.randn(output_dim, output_dim))
        else:
            self.attn_pool = None
            self.ln_post = norm_layer(width)
            self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

        self.init_parameters()

# 用于冻结模型的大部分参数，但保留最后若干组（unlocked_groups）参数可训练。此外，它还支持可选地冻结 BatchNorm 统计量（freeze_bn_stats）。
    def lock(self, unlocked_groups=0, freeze_bn_stats=False):
        for param in self.parameters():
            param.requires_grad = False     # 冻结整个模型

        # 解冻最后 unlocked_groups 组参数
        if unlocked_groups != 0:
            groups = [          # 将模型参数分为若干组，存储在 groups 列表中
                [
                    self.conv1,
                    self.class_embedding,
                    self.positional_embedding,
                    self.ln_pre,
                ],
                *self.transformer.resblocks[:-1],       # Transformer 除最后一层外的所有残差块（通过解包 * 展开为多个组）
                [
                    self.transformer.resblocks[-1],
                    self.ln_post,
                ],      # 包含最后一层 Transformer 残差块和 ln_post（后处理层
                self.proj,          # 投影
            ]
            # 解冻
            def _unlock(x):
                if isinstance(x, Sequence):         # 如果输入是序列（如列表），递归处理每个子组
                    for g in x:
                        _unlock(g)
                else:
                    if isinstance(x, torch.nn.Parameter):   # 如果是 torch.nn.Parameter  - 》  true
                        x.requires_grad = True
                    else:                                   # 否则（如 torch.nn.Module），遍历其所有参数并解冻
                        for p in x.parameters():
                            p.requires_grad = True

            _unlock(groups[-unlocked_groups:])      # 从后往前取 unlocked_groups 组参数并解冻

    def init_parameters(self):
        # FIXME OpenAI CLIP did not define an init for the VisualTransformer
        # TODO experiment if default PyTorch init, below, or alternate init is best.

        # nn.init.normal_(self.class_embedding, std=self.scale)
        # nn.init.normal_(self.positional_embedding, std=self.scale)
        #
        # proj_std = (self.transformer.width ** -0.5) * ((2 * self.transformer.layers) ** -0.5)
        # attn_std = self.transformer.width ** -0.5
        # fc_std = (2 * self.transformer.width) ** -0.5
        # for block in self.transformer.resblocks:
        #     nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
        #     nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
        #     nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
        #     nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)
        #
        # if self.text_projection is not None:
        #     nn.init.normal_(self.text_projection, std=self.scale)
        pass

# 启用或禁用梯度检查点
    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        self.transformer.grad_checkpointing = enable

    def _global_pool(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.global_average_pool:    # 全局平均池化
            return x.mean(dim=1), x     # 对输入 x 的第 1 维（序列长度 L）取均值，得到形状为 (N, D) 的全局特征  ； 返回池化后的特征和原始输入 x（可能用于残差连接或其他任务）
        else:   # 默认情况（取 [CLS] token + 剩余特征）
            return x[:, 0], x[:, 1:]    # 提取x的第 0个token（通常是 [CLS] token），形状为 (N, D)  ； 返回 [CLS] token 和剩余特征 x[:, 1:]（形状为 (N, L-1, D)）

    def forward(self, x: torch.Tensor, out_layers: list):
        # to patches - whether to use dual patchnorm - https://arxiv.org/abs/2302.01327v1
        if self.input_patchnorm:
        # 使用双patch归一化（Dual PatchNorm）
            # einops - rearrange(x, 'b c (h p1) (w p2) -> b (h w) (c p1 p2)')
            x = x.reshape(x.shape[0], x.shape[1], self.grid_size[0], self.patch_size[0], self.grid_size[1],
                          self.patch_size[1])
            x = x.permute(0, 2, 4, 1, 3, 5)
            x = x.reshape(x.shape[0], self.grid_size[0] * self.grid_size[1], -1)    # 展平为 (batch, num_patches, embed_dim)
            x = self.patchnorm_pre_ln(x)    # 应用LayerNorm
            x = self.conv1(x)       # 线性投影（可选）
        else:
        # 传统ViT方式
            x = self.conv1(x)  # 卷积投影 (batch, embed_dim, grid_h, grid_w)
            x = x.reshape(x.shape[0], x.shape[1], -1)  # 展平为 (batch, embed_dim, num_patches)
            x = x.permute(0, 2, 1)  # 转换为 (batch, num_patches, embed_dim)

        # 类嵌入和位置编码  ； 在patch序列前添加一个可学习的class_embedding，用于分类任务 ； 将可学习的positional_embedding加到输入上，提供位置信息。
        x = torch.cat(
            [self.class_embedding.to(x.dtype) +
             torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device),   #  初始化CLS token
             x], dim=1)  # 形状变为 (batch, num_patches + 1, embed_dim)
        x = x + self.positional_embedding.to(x.dtype)   # 添加可学习的位置编码

        # Patch Dropout
        x = self.patch_dropout(x)
        x = self.ln_pre(x)

        "Transformer编码器"
        x = x.permute(1, 0, 2)  # NLD -> LND
        x, patch_tokens = self.transformer(x, out_layers)   # 前向传播 获得中间层输出
        x = x.permute(1, 0, 2)  # LND -> NLD
        patch_tokens = [patch_tokens[t].permute(1, 0, 2) for t in range(len(patch_tokens))]  # LND -> NLD
        # patch_tokens = patch_tokens.permute(1, 0, 2)  # LND -> NLD

        "全局池化"
        if self.attn_pool is not None:
            x = self.attn_pool(x)   # 注意力池化（可选）
            x = self.ln_post(x)      # 后归一化
            pooled, tokens = self._global_pool(x)    # 全局池化（如取CLS token或均值）
        else:
            pooled, tokens = self._global_pool(x)   # 默认池化
            pooled = self.ln_post(pooled)
            # patch_pooled, patch_tokens = self._global_pool(patch_tokens)
            # tokens = self.ln_post(tokens)

        "投影"
        if self.proj is not None:
            pooled = pooled @ self.proj
            # patch_tokens = patch_tokens @ self.proj  # 不知道能不能行
            # tokens = tokens @ self.proj
        "输出"
        if self.output_tokens:
            return pooled, patch_tokens
        return pooled, patch_tokens     # 返回全局嵌入 + 所有 token 嵌入


class TextTransformer(nn.Module):
    output_tokens: torch.jit.Final[bool]

    def __init__(
            self,
            context_length: int = 77,
            vocab_size: int = 49408,
            width: int = 512,
            heads: int = 8,
            layers: int = 12,
            ls_init_value: float = None,
            output_dim: int = 512,
            act_layer: Callable = nn.GELU,
            norm_layer: Callable = LayerNorm,
            embed_cls: bool = False,
            pad_id: int = 0,
            output_tokens: bool = False,
    ):
        super().__init__()
        self.output_tokens = output_tokens
        self.num_pos = self.context_length = context_length
        self.vocab_size = vocab_size
        self.width = width
        self.output_dim = output_dim
        self.heads = heads
        self.pad_id = pad_id

        self.text_projection = nn.Parameter(torch.empty(width, output_dim))

        "cls token"
        if embed_cls:   # 如果启用 embed_cls，会在序列前添加一个 可学习的CLS token（类似BERT），用于全局特征提取
            self.cls_emb = nn.Parameter(torch.empty(width))     # 可学习的CLS token
            self.num_pos += 1       # 序列长度+1（CLS token）
        else:
            self.cls_emb = None

        "嵌入层    token嵌入     位置嵌入"
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.positional_embedding = nn.Parameter(torch.empty(self.num_pos, width))

        self.transformer = Transformer(
            width=width,
            layers=layers,
            heads=heads,
            ls_init_value=ls_init_value,
            act_layer=act_layer,
            norm_layer=norm_layer,
        )
        # 最终归一化层
        self.ln_final = norm_layer(width)
        # 注意力掩码
        self.register_buffer('attn_mask', self.build_attention_mask(), persistent=False) #生成静态的注意力掩码 将掩码注册为模型的缓冲区（不参与训练，但随模型移动设备）
        # 参数初始化
        self.init_parameters()

    "初始化模型的所有可学习参数"
    def init_parameters(self):
        nn.init.normal_(self.token_embedding.weight, std=0.02)  # Token 嵌入初始化
        nn.init.normal_(self.positional_embedding, std=0.01)    # 位置编码初始化
        if self.cls_emb is not None:                            # 可选 CLS Token 初始化
            nn.init.normal_(self.cls_emb, std=0.01)

        "Transformer 参数初始化"
        proj_std = (self.transformer.width ** -0.5) * ((2 * self.transformer.layers) ** -0.5)   # 注意力输出和MLP投影层的标准差
        attn_std = self.transformer.width ** -0.5       # 注意力查询/键/值投影的标准差
        fc_std = (2 * self.transformer.width) ** -0.5   # MLP中间层（c_fc）的标准差
        for block in self.transformer.resblocks:    # 对每一层Transformer块（resblocks）的参数进行初始化
            nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
            nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)
        "文本投影矩阵初始化"
        if self.text_projection is not None:
            nn.init.normal_(self.text_projection, std=self.transformer.width ** -0.5)

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        self.transformer.grad_checkpointing = enable

    "生成上三角矩阵形式的注意力掩码，用于屏蔽未来位置的信息"
    def build_attention_mask(self):
        # lazily create causal attention mask, with full attention between the tokens
        # pytorch uses additive attention mask; fill with -inf
        mask = torch.empty(self.num_pos, self.num_pos)  # 创建空张量
        mask.fill_(float("-inf"))   # 初始时 整个矩阵填充为 -inf（负无穷）
        mask.triu_(1)  # zero out the lower diagonal   上三角
        return mask

    "构建一个CLS Token 的注意力掩码，确保在多头注意力机制中，CLS Token 能够关注所有文本 Token，同时文本 Token 只能关注其他文本 Token（不能关注 CLS Token）"
    def build_cls_mask(self, text, cast_dtype: torch.dtype):
        #   标记非填充位置
        cls_mask = (text != self.pad_id).unsqueeze(1)   #   unsqueeze(1) 将形状从 (batch_size, seq_len) 变为 (batch_size, 1, seq_len)
        #  扩展掩码以包含 CLS Token    使用 F.pad 在序列维度（seq_len）左侧填充 1 个位置（(1, 0)），并在其他维度填充 0    -> (batch_size, 1, seq_len + 1)
        cls_mask = F.pad(cls_mask, (1, 0, cls_mask.shape[2], 0), value=1.0)  # value=1.0 表示填充值为 True（因为后续会转换为 float("-inf")，这里先标记为有效区域）
        #  初始化加法掩码
        additive_mask = torch.empty(cls_mask.shape, dtype=cast_dtype, device=cls_mask.device)
        additive_mask.fill_(0)  # 创建与 cls_mask 形状相同的空张量，并填充 0
        #  屏蔽无效位置                                            cls_mask 为 False 的位置填充 -inf
        additive_mask.masked_fill_(~cls_mask, float("-inf")) #  ~cls_mask 取反，表示填充符和文本 Token 不能关注 CLS Token 的位置
        #   多头注意力扩展                                  在批次维度（dim=0）重复 additive_mask self.heads 次
        additive_mask = torch.repeat_interleave(additive_mask, self.heads, 0)   # (batch_size, 1, seq_len + 1) -> (batch_size * heads, 1, seq_len + 1)
        return additive_mask

    " batch 维度扩展  将单个样本复制 N 次以形成一个小批量"
    def _repeat(self, t, N: int):
        return t.reshape(1, 1, -1).repeat(N, 1, 1)

    def forward(self, text):
        cast_dtype = self.transformer.get_cast_dtype()
        seq_len = text.shape[1]

        x = self.token_embedding(text).to(cast_dtype)  # text 转为嵌入向量  [batch_size, n_ctx, d_model]
        attn_mask = self.attn_mask
        # 处理cls token
        if self.cls_emb is not None:
            seq_len += 1     # 序列长度 +1（因为要添加 CLS token

            # 将 cls_emb 复制 batch_size 次，形状 [1, d_model] -》 [batch_size, 1, d_model]    然后拼接到 x 的序列维度（dim=1）
            x = torch.cat([x, self._repeat(self.cls_emb, x.shape[0])], dim=1)

            cls_mask = self.build_cls_mask(text, cast_dtype)    # CLS Token 的注意力掩码
            attn_mask = attn_mask[None, :seq_len, :seq_len] + cls_mask[:, :seq_len, :seq_len]   #

        x = x + self.positional_embedding[:seq_len].to(cast_dtype)

        # transformer处理
        x = x.permute(1, 0, 2)  # NLD -> LND
        x, attn, patch_tokens = self.transformer(x, attn_mask=attn_mask)
        x = x.permute(1, 0, 2)  # LND -> NLD

        # 池化处理
        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        if self.cls_emb is not None:    # cls token
            pooled, tokens = x[:, -1], x[:, :-1]    # 取最后一个 token（CLS）作为全局表示，其余作为 token 嵌入
            pooled = self.ln_final(pooled)  # 归一化
        else:   #  EOT（End of Text）Token
            x = self.ln_final(x)
            pooled, tokens = x[torch.arange(x.shape[0]), text.argmax(dim=-1)], x    # 最大ID

        if self.text_projection is not None:
            pooled = pooled @ self.text_projection      # 文本投影

        if self.output_tokens:
            return pooled, tokens   # 返回全局嵌入 + 所有 token 嵌入

        return pooled               # 仅返回全局嵌入

