""" CLIP Model

Adapted from https://github.com/openai/CLIP. Originally MIT License, Copyright (c) 2021 OpenAI.
"""
from dataclasses import dataclass
import logging
import math
from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from .transformer import LayerNormFp32, LayerNorm, QuickGELU, Attention, VisionTransformer, TextTransformer
from .utils import to_2tuple

@dataclass
class CLIPVisionCfg:    # CLIP视觉模型的配置
    layers: Union[Tuple[int, int, int, int], int] = 12  # Transformer的层数，可以是整数(所有stage相同)或4个整数的元组(不同stage不同层数)   默认12层，类似于ViT-Base
    width: int = 768        # width: 隐藏层维度(768维，ViT-Base标准)
    head_width: int = 64    # head_width: 每个注意力头的维度
    mlp_ratio: float = 4.0  # MLP层的扩展比例(768 → 3072 → 768)
    patch_size: int = 16     # 图像分块大小(16x16像素)
    image_size: Union[Tuple[int, int], int] = 224   # 输入图像分辨率(224x224)
    ls_init_value: Optional[float] = None  # Layer Scale初始化值，用于稳定深度Transformer训练
    patch_dropout: float = 0.  #Patch丢弃率，数据增强技术，随机丢弃图像块 - 0.5 to 0.75 recommended in the paper for optimal results
    input_patchnorm: bool = False # 是否对每个patch单独进行LayerNorm, 原始CLIP只在Transformer块后使用LayerNorm
    global_average_pool: bool = False  # 使用全局平均池化代替CLS token, 替代原始ViT的[CLS] token方案
    attentional_pool: bool = False # 注意力池化器，使用可学习的查询向量聚合特征
    n_queries: int = 256    # 查询向量数量
    attn_pooler_heads: int = 8 # 注意力头数
    timm_model_name: str = None  # 使用timm库的预定义模型覆盖架构参数
    timm_model_pretrained: bool = False  # 是否加载ImageNet预训练权重
    timm_pool: str = 'avg'  # 特征池化方式(平均池化、注意力池化等)
    timm_proj: str = 'linear'  # 投影层类型(线性或MLP)
    timm_proj_bias: bool = False  # 是否在投影层使用偏置
    timm_drop: float = 0.  # 分类头dropout率
    timm_drop_path: Optional[float] = None  # 随机深度衰减率(Stochastic Depth)
    output_tokens: bool = False     # 是否输出所有token的嵌入而不仅仅是池化后的特征


@dataclass
class CLIPTextCfg:  #CLIP文本编码器的配置
    context_length: int = 77    # 上下文长度，即模型处理的最大token数量。CLIP中默认是77，包括起始符、文本和结束符。
    vocab_size: int = 49408     #  词汇表大小(49408)，与CLIP的BPE tokenizer匹配
    width: int = 512            # Transformer模型的隐藏层维度（特征维度）
    heads: int = 8              # 注意力头数(8个头)
    layers: int = 12            # Transformer层数(12层)
    ls_init_value: Optional[float] = None  # Layer Scale初始化值，用于稳定深度Transformer训练
    hf_model_name: str = None               # HuggingFace模型名称，如果指定则使用HF模型
    hf_tokenizer_name: str = None           # HF tokenizer名称(默认为None，使用与模型相同的名称)
    hf_model_pretrained: bool = True        # 是否加载HF预训练权重
    proj: str = 'mlp'                       # 投影层类型
    pooler_type: str = 'mean_pooler'        #  池化器类型，用于从token序列提取整体表示  'mean_pooler': 平均池化(常用)
    embed_cls: bool = False                 #  是否嵌入[CLS] token
    pad_id: int = 0                         # 填充token的ID(通常为0)
    output_tokens: bool = False             # 是否输出所有token的嵌入而不仅仅是池化后的特征

# 混合精度训练中数据类型转换
def get_cast_dtype(precision: str):     #数据类型	          位数	   范围	       精度	  适用场景
    cast_dtype = None                   # torch.float32	  32位	   标准	       高	   默认精度，训练稳定性好
    if precision == 'bf16':             # torch.bfloat16  16位	与float32相同   较低	   训练稳定性更好，适合AMP（支持BF16的硬件）
        cast_dtype = torch.bfloat16
    elif precision == 'fp16':           # torch.float16	  16位	   较小	        较低	    节省内存，加速训练（NVIDIA GPU
        cast_dtype = torch.float16
    return cast_dtype

# 构建CLIP视觉编码器
def _build_vision_tower(
        embed_dim: int,                              # 输出嵌入维度
        vision_cfg: CLIPVisionCfg,                   # 视觉配置对象
        quick_gelu: bool = False,                   # 是否使用QuickGELU激活函数
        cast_dtype: Optional[torch.dtype] = None,   # 混合精度数据类型
):
    if isinstance(vision_cfg, dict):        # 支持从字典创建配置对象，提高灵活性
        vision_cfg = CLIPVisionCfg(**vision_cfg)

    # OpenAI models are pretrained w/ QuickGELU but native nn.GELU is both faster and more
    # memory efficient in recent PyTorch releases (>= 1.10).
    # NOTE: timm models always use native GELU regardless of quick_gelu flag.
    act_layer = QuickGELU if quick_gelu else nn.GELU        # 激活函数选择

    vision_heads = vision_cfg.width // vision_cfg.head_width        # 计算注意力头数：隐藏维度 / 每个头的维度
    # 归一化层 ， 混合精度训练时: 使用LayerNormFp32保持计算精度    全精度训练时: 使用普通LayerNorm
    norm_layer = LayerNormFp32 if cast_dtype in (torch.float16, torch.bfloat16) else LayerNorm

    visual = VisionTransformer(
        image_size=vision_cfg.image_size,       #  输入图像尺寸
        patch_size=vision_cfg.patch_size,       # 分块大小
        width=vision_cfg.width,                 # 隐藏层维度
        layers=vision_cfg.layers,               # Transformer层数
        heads=vision_heads,                       # 注意力头数
        mlp_ratio=vision_cfg.mlp_ratio,              # MLP扩展比例
        ls_init_value=vision_cfg.ls_init_value,     # Layer Scale初始化
        patch_dropout=vision_cfg.patch_dropout,         # Patch丢弃率
        input_patchnorm=vision_cfg.input_patchnorm,      # 输入PatchNorm
        global_average_pool=vision_cfg.global_average_pool,     # 全局平均池化
        attentional_pool=vision_cfg.attentional_pool,            # 注意力池化
        n_queries=vision_cfg.n_queries,                      # 注意力查询数
        attn_pooler_heads=vision_cfg.attn_pooler_heads,         # 池化器头数
        output_tokens=vision_cfg.output_tokens,              # 是否输出tokens
        output_dim=embed_dim,                                # 输出投影维度
        act_layer=act_layer,                                 # 激活函数
        norm_layer=norm_layer                                # 归一化层
    )

    return visual

# 构建CLIP文本编码器
def _build_text_tower(
        embed_dim: int,                     #  输出嵌入维度
        text_cfg: CLIPTextCfg,              # 文本配置对象
        quick_gelu: bool = False,           # 是否使用QuickGELU激活函数
        cast_dtype: Optional[torch.dtype] = None,   # 混合精度数据类型
):
    if isinstance(text_cfg, dict):          # 支持从字典创建配置对象
        text_cfg = CLIPTextCfg(**text_cfg)
    # 激活函数   归一化
    act_layer = QuickGELU if quick_gelu else nn.GELU
    norm_layer = LayerNormFp32 if cast_dtype in (torch.float16, torch.bfloat16) else LayerNorm

    text = TextTransformer(
        context_length=text_cfg.context_length,      # 上下文长度（最大token数）
        vocab_size=text_cfg.vocab_size,             #  # 词汇表大小
        width=text_cfg.width,                        # 隐藏层维度
        heads=text_cfg.heads,                        # 注意力头数
        layers=text_cfg.layers,                       # Transformer层数
        ls_init_value=text_cfg.ls_init_value,        # Layer Scale初始化
        output_dim=embed_dim,                        # 输出投影维度
        embed_cls=text_cfg.embed_cls,                 # 是否嵌入CLS token
        output_tokens=text_cfg.output_tokens,         # 是否输出所有token
        pad_id=text_cfg.pad_id,                      # 填充token ID
        act_layer=act_layer,                        # 激活函数
        norm_layer=norm_layer                       # 归一化层
    )

    return text


class CLIP(nn.Module):
    output_dict: torch.jit.Final[bool]  # JIT编译提示，表示output_dict是最终类型

    def __init__(
            self,
            embed_dim: int,                 # 共享的嵌入维度
            vision_cfg: CLIPVisionCfg,      # 视觉配置
            text_cfg: CLIPTextCfg,            # 文本配置
            quick_gelu: bool = False,        # 激活函数选择
            cast_dtype: Optional[torch.dtype] = None,   # 混合精度
            output_dict: bool = False,      # 输出格式控制
    ):
        super().__init__()
        self.output_dict = output_dict
        # 构建视觉编码器（完整的模型）
        self.visual = _build_vision_tower(embed_dim, vision_cfg, quick_gelu, cast_dtype)

        # 构建文本编码器，但分解其组件      这种分解设计允许更灵活地重写文本编码过程。
        text = _build_text_tower(embed_dim, text_cfg, quick_gelu, cast_dtype)
        self.transformer = text.transformer     # Transformer主体
        self.vocab_size = text.vocab_size         # 词汇表大小
        self.token_embedding = text.token_embedding     # Token嵌入层
        self.positional_embedding = text.positional_embedding       # 位置编码
        self.ln_final = text.ln_final                # 最终层归一化
        self.text_projection = text.text_projection      # 文本投影层
        self.register_buffer('attn_mask', text.attn_mask, persistent=False)     # 注意力掩码
        # 可学习的温度参数，初始值为ln(1 / 0.07)    用于缩放相似度矩阵，控制对比学习的难易程度
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

#   使用预训练的视觉编码器（保持锁定），只训练文本编码器来对齐图像-文本对
    def lock_image_tower(self, unlocked_groups=0, freeze_bn_stats=False):
        # lock image tower as per LiT - https://arxiv.org/abs/2111.07991
        self.visual.lock(unlocked_groups=unlocked_groups, freeze_bn_stats=freeze_bn_stats)

# 梯度检查点  节省内存
    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        self.visual.set_grad_checkpointing(enable)
        self.transformer.grad_checkpointing = enable

    def encode_image(self, image, out_layers):

        x = image
        # to patches - whether to use dual patchnorm - https://arxiv.org/abs/2302.01327v1   两种分块方式：使用或不用双路径归一化
        # 双路径归一化 ：
        # 显式保留分块内部结构：在归一化前保留(c, p1, p2)的层次信息，便于后续卷积处理。
        # 更细粒度的归一化：对每个分块的特征单独归一化，可能比传统方法（如直接对图像归一化）更有效。
        # 灵活性：conv1可以降维或增强特征，适应不同任务需求。
        if self.visual.input_patchnorm:
            # einops - rearrange(x, 'b c (h p1) (w p2) -> b (h w) (c p1 p2)')  重排列
            x = x.reshape(x.shape[0], x.shape[1],
                          self.visual.grid_size[0],
                          self.visual.patch_size[0],
                          self.visual.grid_size[1],
                          self.visual.patch_size[1])
            x = x.permute(0, 2, 4, 1, 3, 5)

            x = x.reshape(x.shape[0], self.visual.grid_size[0] * self.visual.grid_size[1], -1)
            x = self.visual.patchnorm_pre_ln(x)     # 预层归一化
            x = self.visual.conv1(x)        # nn.Linear（全连接）
        else:
            # 标准ViT分块方式：使用卷积提取patch特征
            x = self.visual.conv1(x)  ## [batch, channels, height, width] -> [batch, width, grid, grid]     nn.Conv2d（局部卷积）
            x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [batch, width, grid**2]
            x = x.permute(0, 2, 1)  # [batch, grid**2, width]


        # class embeddings and positional embeddings
        # 输入：一堆分块（如拼图碎片）。           [batch_size, num_patches, width]
        # 输出：在拼图碎片前加了一个“特殊碎片”（分类标记），这个碎片会通过模型学习代表“整张拼图”的特征。     [batch_size, num_patches + 1, width]
        # 作用：让模型既能处理局部细节（分块），又能通过分类标记输出全局判断（如图像类别）。
        x = torch.cat(
            [self.visual.class_embedding.to(x.dtype) +
             torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device),
             x], dim=1)  # shape = [*, grid ** 2 + 1, width]

        #  将位置嵌入（positional embeddings）加到输入特征上，为 Transformer 提供分块（patch）的位置信息
        x = x + self.visual.positional_embedding.to(x.dtype)

        # a patch_dropout of 0. would mean it is disabled and this function would do nothing but return what was passed in
        x = self.visual.patch_dropout(x)    # 分块随机丢取
        x = self.visual.ln_pre(x)           # 预归一化

        x = x.permute(1, 0, 2)  # NLD -> LND

        patch_tokens = []

        idx = 0
        for r in self.visual.transformer.resblocks:   # 遍历 Transformer 的残差块（resblocks），在指定层（out_layers）提取特征（patch_tokens）
            idx += 1
            # add prompt here
            x, attn_tmp = r(x, attn_mask=None)  # 前向传播
            if idx in out_layers:
                patch_tokens.append(x)

        x = x.permute(1, 0, 2)  # LND -> NLD
        patch_tokens = [patch_tokens[t].permute(1, 0, 2) for t in range(len(patch_tokens))]  # LND -> NLD

        # 注意力池化（可选）
        if self.visual.attn_pool is not None:
            x = self.visual.attn_pool(x)    #  对 (N, L, D) 的 token 序列做注意力池化
            x = self.visual.ln_post(x)      #  池化后的 LayerNorm
            pooled, tokens = self.visual._global_pool(x)    # 进一步全局池化
        else:
            pooled, tokens = self.visual._global_pool(x)    # 直接全局池化
            pooled = self.visual.ln_post(pooled)            # 全局池化后的 LayerNorm

        # 投影层（可选）
        if self.visual.proj is not None:
            pooled = pooled @ self.visual.proj  #  pooled特征通过矩阵乘法调整到与 文本特征 相同的维度

        # 输出        ？？？？？   一样   ????
        if self.visual.output_tokens:
            return pooled, patch_tokens
        return pooled, patch_tokens

    def encode_text(self, text):
        cast_dtype = self.transformer.get_cast_dtype()  # 确定计算时使用的数据类型（如 torch.float16 或 torch.float32）

        x = self.token_embedding(text).to(cast_dtype)  # [batch_size, n_ctx, d_model]  将文本 token 转换为嵌入向量。

        x = x + self.positional_embedding.to(cast_dtype)    # 嵌入位置编码  位置编码形状为[n_ctx, d_model]
        x = x.permute(1, 0, 2)  # NLD -> LND    Transformer 的残差块通常期望输入形状为 [seq_len, batch_size, features]

        for r in self.visual.transformer.resblocks:     # Transformer 残差块处理    self.visual.transformer 是视觉编码器的一部分，多模态模型（如视觉-语言模型）
            # add prompt here

            x, attn_tmp = r(x, attn_mask=self.attn_mask)

        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x)  # [batch_size, n_ctx, transformer.width]  最终归一化

        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection  # 从 Transformer 输出中提取 [EOT] token 的特征并投影到目标空间
        return x


# 将 PyTorch 模型（nn.Module）中的权重参数转换为低精度（float16 或 bfloat16），以减少显存占用并加速计算
def convert_weights_to_lp(model: nn.Module, dtype=torch.float16):
    """Convert applicable model parameters to low-precision (bf16 or fp16)"""

    def _convert_weights(l):
        # 转换卷积层和线性层的权重
        if isinstance(l, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            l.weight.data = l.weight.data.to(dtype)
            if l.bias is not None:
                l.bias.data = l.bias.data.to(dtype)
        # 转换多头注意力层（MultiheadAttention）和自定义 Attention 层的权重
        if isinstance(l, (nn.MultiheadAttention, Attention)):
            for attr in [*[f"{s}_proj_weight" for s in ["in", "q", "k", "v"]], "in_proj_bias", "bias_k", "bias_v"]:
                tensor = getattr(l, attr)
                if tensor is not None:
                    tensor.data = tensor.data.to(dtype)
        # 转换特定名称的投影矩阵（如 text_projection 或 proj）
        for name in ["text_projection", "proj"]:
            if hasattr(l, name):
                attr = getattr(l, name)
                if attr is not None:
                    attr.data = attr.data.to(dtype)

    model.apply(_convert_weights)


convert_weights_to_fp16 = convert_weights_to_lp  # backwards compat


# used to maintain checkpoint compatibility   将旧格式的模型状态字典（state_dict）转换为新的命名格式，主要是为了保持检查点（checkpoint）的兼容性
def convert_to_custom_text_state_dict(state_dict: dict):
    if 'text_projection' in state_dict:
        # old format state_dict, move text tower -> .text
        new_state_dict = {}
        for k, v in state_dict.items():
            if any(k.startswith(p) for p in (
                'text_projection',
                'positional_embedding',
                'token_embedding',
                'transformer',
                'ln_final',
            )):
                k = 'text.' + k
            new_state_dict[k] = v
        return new_state_dict
    return state_dict

# 根据 OpenAI 的 state_dict 自动推断模型结构（如视觉/文本编码器的层数、宽度等），并构建对应的 CLIP 模型
def build_model_from_openai_state_dict(
        state_dict: dict,
        quick_gelu=True,
        cast_dtype=torch.float16,
):
    vit = "visual.proj" in state_dict
    # vit=true -》 使用vit结构 ； vit=False -》 使用resnet结构
    if vit:
        vision_width = state_dict["visual.conv1.weight"].shape[0]   # 输入通道数（通常是3）
        vision_layers = len(
            [k for k in state_dict.keys() if k.startswith("visual.") and k.endswith(".attn.in_proj_weight")])   # Transformer 层数
        vision_patch_size = state_dict["visual.conv1.weight"].shape[-1]         # 图像分块大小（如 16x16）
        grid_size = round((state_dict["visual.positional_embedding"].shape[0] - 1) ** 0.5)  # 计算网格大小
        image_size = vision_patch_size * grid_size  # 输入图像大小（如224x224）
    else:
        counts: list = [
            len(set(k.split(".")[2] for k in state_dict if k.startswith(f"visual.layer{b}"))) for b in [1, 2, 3, 4]]
        vision_layers = tuple(counts)   # 每个 ResNet stage 的块数 ，如 (3, 4, 6, 3)
        vision_width = state_dict["visual.layer1.0.conv1.weight"].shape[0]  # ResNet 的初始通道数（如 64）
        output_width = round((state_dict["visual.attnpool.positional_embedding"].shape[0] - 1) ** 0.5)  # 输出网格大小
        vision_patch_size = None    # ResNet 不适用 patch 概念
        assert output_width ** 2 + 1 == state_dict["visual.attnpool.positional_embedding"].shape[0]
        image_size = output_width * 32  # 默认 ResNet 输入为 224x224（32×7=224）

    embed_dim = state_dict["text_projection"].shape[1]          # 文本和视觉的共享维度
    context_length = state_dict["positional_embedding"].shape[0]     # 最大文本序列长度（如77
    vocab_size = state_dict["token_embedding.weight"].shape[0]  # 词汇表大小
    transformer_width = state_dict["ln_final.weight"].shape[0]  # Transformer 隐藏层宽度（如512）
    transformer_heads = transformer_width // 64
    transformer_layers = len(set(k.split(".")[2] for k in state_dict if k.startswith(f"transformer.resblocks")))

    vision_cfg = CLIPVisionCfg(     # 配置视觉编码器
        layers=vision_layers,
        width=vision_width,
        patch_size=vision_patch_size,
        image_size=image_size,
    )
    text_cfg = CLIPTextCfg(         # 配置文本编码器
        context_length=context_length,
        vocab_size=vocab_size,
        width=transformer_width,
        heads=transformer_heads,
        layers=transformer_layers,
    )
    model = CLIP(                   # 初始化 CLIP 模型，传入共享维度 embed_dim 和配置参数
        embed_dim,
        vision_cfg=vision_cfg,
        text_cfg=text_cfg,
        quick_gelu=quick_gelu,  # OpenAI models were trained with QuickGELU
        cast_dtype=cast_dtype,
    )

    for key in ["input_resolution", "context_length", "vocab_size"]:
        state_dict.pop(key, None)   # 移除无关的键（如 OpenAI 的 state_dict 可能包含这些元数据）

    convert_weights_to_fp16(model)  # OpenAI state dicts are partially converted to float16  将部分权重转换为 float16（OpenAI的权重是混合精度）
    model.load_state_dict(state_dict)   # 加载权重
    return model.eval()

# 将 PyTorch 模型转换为 TorchScript 格式（通过 torch.jit.trace_module），以便优化模型性能或导出模型
def trace_model(model, batch_size=256, device=torch.device('cpu')):
    model.eval()
    image_size = model.visual.image_size
    example_images = torch.ones((batch_size, 3, image_size, image_size), device=device)
    example_text = torch.zeros((batch_size, model.context_length), dtype=torch.int, device=device)
    model = torch.jit.trace_module(
        model,
        inputs=dict(
            forward=(example_images, example_text),
            encode_text=(example_text,),
            encode_image=(example_images,)
        ))
    model.visual.image_size = image_size
    return model

# 载预训练模型时调整位置嵌入（positional embedding）的尺寸，以适应目标模型中不同的网格大小（grid_size）
def resize_pos_embed(state_dict, model, interpolation: str = 'bicubic'):
    # Rescale the grid of position embeddings when loading from state_dict
    old_pos_embed = state_dict.get('visual.positional_embedding', None)
    if old_pos_embed is None or not hasattr(model.visual, 'grid_size'):
        return          # 如果 state_dict 中没有位置嵌入，或目标模型没有 grid_size 属性，直接返回。
    grid_size = to_2tuple(model.visual.grid_size)   # 目标网格尺寸，如 (14, 14)
    extra_tokens = 1  # FIXME detect different token configs (ie no class token, or more)   特殊token（如 [CLS]）的数量
    new_seq_len = grid_size[0] * grid_size[1] + extra_tokens    # 新位置嵌入的总长度
    if new_seq_len == old_pos_embed.shape[0]:
        return          # 尺寸已匹配，无需调整

    if extra_tokens:
        pos_emb_tok, pos_emb_img = old_pos_embed[:extra_tokens], old_pos_embed[extra_tokens:]
    else:
        pos_emb_tok, pos_emb_img = None, old_pos_embed
    old_grid_size = to_2tuple(int(math.sqrt(len(pos_emb_img)))) # 旧网格尺寸，如 (12, 12)

    logging.info('Resizing position embedding grid-size from %s to %s', old_grid_size, grid_size)
    #  (num_patches, dim)  -》 (1, H, W, dim)  -》 (1, dim, H, W)
    pos_emb_img = pos_emb_img.reshape(1, old_grid_size[0], old_grid_size[1], -1).permute(0, 3, 1, 2)
    # 通过插值将位置嵌入从 old_grid_size 缩放到目标 grid_size
    pos_emb_img = F.interpolate(
        pos_emb_img,
        size=grid_size,
        mode=interpolation,
        align_corners=False,
    )
    # 恢复为 (1, H, W, dim)    合并空间维度为 (1, new_num_patches, dim)      移除批次维度，得到 (new_num_patches, dim)
    pos_emb_img = pos_emb_img.permute(0, 2, 3, 1).reshape(1, grid_size[0] * grid_size[1], -1)[0]
    # 合并位置嵌入并更新
    state_dict
    if pos_emb_tok is not None:
        new_pos_embed = torch.cat([pos_emb_tok, pos_emb_img], dim=0)
    else:
        new_pos_embed = pos_emb_img
    state_dict['visual.positional_embedding'] = new_pos_embed
