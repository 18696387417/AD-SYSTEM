from typing import Union, List, Optional
import numpy as np
import torch
from pkg_resources import packaging
from torch import nn
from torch.nn import functional as F
from .clip_model import CLIP
from .simple_tokenizer import SimpleTokenizer as _Tokenizer
from sklearn.cluster import KMeans

class ProjectLayer(nn.Module):
    def __init__(self, input_dim, output_dim, num_replicas, stack=False, is_array=True):
        super(ProjectLayer, self).__init__()

        self.head = nn.ModuleList([nn.Linear(input_dim, output_dim) for _ in range(num_replicas)])  # 创建多个并行的线性投影层  每个尺度特征使用独立的投影头进行变换
        self.num_replicas = num_replicas    # 投影头数量 （特征尺度数量）
        self.stack = stack                  # 是否输出为 tensor
        self.is_array = is_array            # 输入是否为数组形式（多尺度特征）

    def forward(self, tokens):
        out_tokens = []                     # 初始化输出列表
        for i in range(self.num_replicas):  # 遍历所有投影头
            if self.is_array:                       # tokens[i]: [batch_size, num_tokens, feature_dim]    取所有批次，从第1个token开始到最后，所有特征维度
                temp = self.head[i](tokens[i][:, 1:, :]) # for ViT, we exclude the class token and only extract patch tokens here.
            else:
                temp = self.head[i](tokens)

            out_tokens.append(temp)

        if self.stack:                      #  tensor   [B, num_replicas, L-1, output_dim]
            out_tokens = torch.stack(out_tokens, dim=1)

        return out_tokens

class PromptLayer(nn.Module):
    def __init__(self, channel, length, depth, is_text, prompting_type, enabled=True):
        super(PromptLayer, self).__init__()

        self.channel = channel
        self.length = length
        self.depth = depth
        self.is_text = is_text      # 是否是文本模态（True=文本，False=视觉）
        self.enabled = enabled      # 是否启用提示层

        self.prompting_type = prompting_type

        if self.enabled: # only when enabled, the parameters should be constructed
            if 'S' in prompting_type: # static prompts
                # learnable
                self.static_prompts = nn.ParameterList(
                    [nn.Parameter(torch.empty(self.length, self.channel))
                     for _ in range(self.depth)])    # 每层都有独立的提示向量
                # 对每层的提示参数进行正态分布初始化
                for single_para in self.static_prompts:
                    nn.init.normal_(single_para, std=0.02)  # 标准初始化方法

            if 'D' in prompting_type: # dynamic prompts
                self.dynamic_prompts = [0.] # place holder  占位符，实际动态提示在forward中生成

    def set_dynamic_prompts(self, dynamic_prompts):
        self.dynamic_prompts = dynamic_prompts

    def forward_text(self, resblock, indx, x, k_x=None, v_x=None, attn_mask: Optional[torch.Tensor] = None):
        # resblock: Transformer层模块
        # indx: 当前层索引（0-based）
        # x: 输入序列 [seq_len, batch_size, hidden_dim]
        # k_x, v_x: 可选的key/value输入（用于cross-attention）
        # attn_mask: 注意力掩码
        if self.enabled:    # 启用提示层
            length = self.length

            # only prompt the first J layers    只在前J层添加提示（J = self.depth）
            if indx < self.depth:
                # 根据提示类型组合提示向量
                if 'S' in self.prompting_type and 'D' in self.prompting_type: # both
                    # 扩展静态提示到batch维度 [1, length, hidden] -> [batch, length, hidden]
                    static_prompts = self.static_prompts[indx].unsqueeze(0).expand(x.shape[1], -1, -1)
                    textual_context = self.dynamic_prompts + static_prompts
                elif 'S' in self.prompting_type:  # static
                    static_prompts = self.static_prompts[indx].unsqueeze(0).expand(x.shape[1], -1, -1)
                    textual_context = static_prompts
                elif 'D' in self.prompting_type:  # dynamic
                    textual_context = self.dynamic_prompts
                else:
                    print('You should at least choose one type of prompts when the prompting branches are not none.')
                    raise NotImplementedError

            if indx == 0:  # for the first layer    第一层保持原样
                x = x
            else:
                if indx < self.depth:  # replace with learnalbe tokens  在前J层替换为可学习token
                    # 分解原始序列
                    prefix = x[:1, :, :]    # 第一个token（通常是[CLS]）
                    suffix = x[1 + length:, :, :]   # 原始内容token（去掉前length+1个）

                    # 调整提示向量的维度顺序 [batch, length, hidden] -> [length, batch, hidden]
                    textual_context = textual_context.permute(1, 0, 2).half()
                    x = torch.cat([prefix, textual_context, suffix], dim=0)   # 重组序列：[CLS] + 提示向量 + 内容token
                else:  # keep the same  超出指定层数，保持原样
                    x = x
        else:   # 提示层禁用，直接传递输入
            x = x
        # 使用重组后的序列进行Transformer计算
        x, attn_tmp = resblock(q_x=x, k_x=k_x, v_x= v_x, attn_mask=attn_mask)

        return x, attn_tmp

    def forward_visual(self, resblock, indx, x, k_x=None, v_x=None, attn_mask: Optional[torch.Tensor] = None):
        if self.enabled:
            length = self.length

            # only prompt the first J layers
            if indx < self.depth:
                if 'S' in self.prompting_type and 'D' in self.prompting_type: # both
                    static_prompts = self.static_prompts[indx].unsqueeze(0).expand(x.shape[1], -1, -1)
                    visual_context = self.dynamic_prompts + static_prompts
                elif 'S' in self.prompting_type:  # static
                    static_prompts = self.static_prompts[indx].unsqueeze(0).expand(x.shape[1], -1, -1)
                    visual_context = static_prompts
                elif 'D' in self.prompting_type:  # dynamic
                    visual_context = self.dynamic_prompts
                else:
                    print('You should at least choose one type of prompts when the prompting branches are not none.')
                    raise NotImplementedError


            if indx == 0:  # for the first layer
                visual_context = visual_context.permute(1, 0, 2).half()  #调整提示向量的维度顺序 [batch, length, hidden] -> [length, batch, hidden] 转为半精度
                x = torch.cat([x, visual_context], dim=0)       #  将视觉上下文拼接到输入token序列的末尾
            else:
                if indx < self.depth:  # replace with learnalbe tokens
                    prefix = x[0:x.shape[0] - length, :, :]              # 保留原始序列的前半部分
                    visual_context = visual_context.permute(1, 0, 2).half()   # [batch, length, hidden] -> [length, batch, hidden]
                    x = torch.cat([prefix, visual_context], dim=0)   # 用视觉上下文替换后半部分
                else:  # keep the same
                    x = x
        else:
            x = x

        x, attn_tmp = resblock(q_x=x, k_x=k_x, v_x= v_x, attn_mask=attn_mask)

        if self.enabled:
            tokens = x[:x.shape[0] - length, :, :]
        else:
            tokens = x

        return x, tokens, attn_tmp

    def forward(self, resblock, indx, x, k_x=None, v_x=None, attn_mask: Optional[torch.Tensor] = None):
        if self.is_text:
            return self.forward_text(resblock, indx, x, k_x, v_x, attn_mask)
        else:
            return self.forward_visual(resblock, indx, x, k_x, v_x, attn_mask)


class TextEmbebddingLayer(nn.Module):
    def __init__(self, fixed):
        super(TextEmbebddingLayer, self).__init__()
        self.tokenizer = _Tokenizer()       # 初始化分词器，用于将文本转换为token
        self.ensemble_text_features = {}    # 用于存储预先计算好的文本特征嵌入的字典
        # 正常状态的提示词模板（用于无缺陷样本）
        self.prompt_normal = ['{}', 'flawless {}', 'perfect {}', 'unblemished {}', '{} without flaw',
                              '{} without defect',
                              '{} without damage']
        # 异常状态的提示词模板（用于有缺陷样本）
        self.prompt_abnormal = ['damaged {}', 'broken {}', '{} with flaw', '{} with defect', '{} with damage']
        # 将两种状态的提示词模板组合在一起
        self.prompt_state = [self.prompt_normal, self.prompt_abnormal]
        # 通用的图像质量描述模板（用于增加多样性）
        self.prompt_templates = ['a bad photo of a {}.',
                                 'a low resolution photo of the {}.',
                                 'a bad photo of the {}.',
                                 'a cropped photo of the {}.',
                                 ]
        # 标志位，决定是否固定文本嵌入（不更新） ， 如果 fixed=False，文本嵌入可以微调，适应特定的下游任务
        self.fixed = fixed
# 文本分词  将文本字符串转换为模型可处理的token ID序列                           truncate: 是否截断超长文本，False时超长文本会报错
    def tokenize(self, texts: Union[str, List[str]], context_length: int = 77, truncate: bool = False) -> Union[
        torch.IntTensor, torch.LongTensor]:
        if isinstance(texts, str):       # 如果是单个字符串，转换为列表
            texts = [texts]

        sot_token = self.tokenizer.encoder["<|startoftext|>"]    # 获取开始文本token（Start Of Text）的ID
        eot_token = self.tokenizer.encoder["<|endoftext|>"]     # 结束
        all_tokens = [[sot_token] + self.tokenizer.encode(text) + [eot_token] for text in texts]     #   为每个文本添加特殊token并编码
        # 根据PyTorch版本选择合适的数据类型
        if packaging.version.parse(torch.__version__) < packaging.version.parse("1.8.0"):
            result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)      # 创建形状为 [batch_size, context_length] 的零张量
        else:
            result = torch.zeros(len(all_tokens), context_length, dtype=torch.int)

        for i, tokens in enumerate(all_tokens):
            if len(tokens) > context_length:     # 检查是否超过上下文长度限制
                if truncate:
                    # 截断超长部分，但确保以EOT token结束
                    tokens = tokens[:context_length]
                    tokens[-1] = eot_token  # 确保最后一个token是EOT
                else:    # 不截断时抛出错误
                    raise RuntimeError(f"Input {texts[i]} is too long for context length {context_length}")
            # 将token序列填充到结果张量中
            result[i, :len(tokens)] = torch.tensor(tokens)
            # 剩余部分保持为0（padding）
        return result   # 返回形状为 [batch_size, context_length] 的token ID张量

    ## TODO: text layeer is not compitable with multiple batches...     不支持多批次处理
    def forward(self, model, texts, device):
        text_feature_list = []      # 用于存储每个文本的特征
        # 逐个处理文本（这就是不支持多批次的原因）
        for indx, text in enumerate(texts):
            # 如果使用固定模式（缓存文本特征）
            if self.fixed:
                # 检查是否已经计算过该文本的特征
                if self.ensemble_text_features.get(text) is None:
                    text_features = self.encode_text(model, text, device)    # 如果没有缓存，则编码文本
                    self.ensemble_text_features[text] = text_features       # 缓存结果
                else:
                    text_features = self.ensemble_text_features[text]    # 如果已有缓存，直接使用缓存结果
            else:    # 非固定模式：每次都重新编码，但仍缓存结果
                text_features = self.encode_text(model, text, device)
                self.ensemble_text_features[text] = text_features
            # 将当前文本特征添加到列表中
            text_feature_list.append(text_features)

        text_features = torch.stack(text_feature_list, dim=0)       # 将所有文本特征堆叠成张量
        text_features = F.normalize(text_features, dim=1)            # 对特征进行L2归一化

        return text_features

    def encode_text(self, model, text, device):
        text_features = []      # 用于存储两种状态的文本特征
        # 遍历两种状态：0=正常(normal)，1=异常(abnormal)
        for i in range(len(self.prompt_state)):
            text = text.replace('-', ' ')     # 处理文本中的连字符  为了更好的分词
            prompted_state = [state.format(text) for state in self.prompt_state[i]]        # 为当前状态生成基础提示词
            prompted_sentence = []
            # 为每个基础提示词添加图像质量模板
            for s in prompted_state:
                for template in self.prompt_templates:
                    prompted_sentence.append(template.format(s))
            prompted_sentence = self.tokenize(prompted_sentence, context_length=77).to(device)  # 分词并转移到设备
            # 使用模型编码所有提示词句子
            class_embeddings = model.encode_text(prompted_sentence)
            # 输出形状: [num_prompts, embedding_dim]
            #class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)    # 对每个提示词的嵌入进行L2归一化
            class_embedding = class_embeddings.mean(dim=0)                  # 计算当前状态下所有提示词嵌入的平均值
            #class_embedding /= class_embedding.norm()
            class_embedding = class_embedding / class_embedding.norm()       # 对平均嵌入进行L2归一化
            text_features.append(class_embedding)                            # 将当前状态的特征添加到列表中
        # 将两种状态的特征堆叠起来
        text_features = torch.stack(text_features, dim=1)
        # 输出形状: [embedding_dim, 2]   其中 dim=1: 0=正常状态, 1=异常状态
        return text_features


# Note: the implementation of HSF is slightly different to the reported one, since we found that the upgraded one is more stable.
class HybridSemanticFusion(nn.Module):
    def __init__(self, k_clusters):
        super(HybridSemanticFusion, self).__init__()
        self.k_clusters = k_clusters            # 聚类数量
        self.n_aggregate_patch_tokens = k_clusters * 5      # 要选择的异常token数量
        self.cluster_performer = KMeans(n_clusters=self.k_clusters, n_init="auto")      # KMeans聚类器

    # @torch.no_grad()
    def forward(self, patch_tokens: list, anomaly_maps: list):
        #  聚合多层级异常热力图
        anomaly_map = torch.mean(torch.stack(anomaly_maps, dim=1), dim=1)       # 平均所有层的热力图
        anomaly_map = torch.softmax(anomaly_map, dim=2)[:, :, 1] # 取异常概率，形状: [B, L]     这里dim=2是因为anomaly_maps每个元素形状为[B, L, 2]， 2表示正常和异常

        # extract most abnormal feats       提取最异常的特征token
        selected_abnormal_tokens = []
        k = min(anomaly_map.shape[1], self.n_aggregate_patch_tokens)        # 确保不超过token数量
        top_k_indices = torch.topk(anomaly_map, k=k, dim=1).indices           # 获取top-k异常位置的索引
        for layer in range(len(patch_tokens)):
            # 根据索引从各层选择对应的token
            selected_tokens = patch_tokens[layer]. \
                gather(dim=1, index=top_k_indices.unsqueeze(-1).
                       expand(-1, -1, patch_tokens[layer].shape[-1]))
            selected_abnormal_tokens.append(selected_tokens)

        # use kmeans to extract these centriods
        # Stack the data_preprocess             # 将各层选出的token在特征维度上拼接
        stacked_data = torch.cat(selected_abnormal_tokens, dim=2)        # 形状: [B, k, layers*dim]

        batch_cluster_centers = []
        # Perform K-Means clustering          对每个样本进行K-Means聚类
        for b in range(stacked_data.shape[0]):
            cluster_labels = self.cluster_performer.fit_predict(stacked_data[b, :, :].detach().cpu().numpy())         # 使用K-Means聚类（在CPU上执行）

            # Initialize a list to store the cluster centers
            cluster_centers = []

            # Extract cluster centers for each cluster  为每个聚类提取中心
            for cluster_id in range(self.k_clusters):
                collected_cluster_data = []
                # 从各层收集属于当前聚类的数据
                for abnormal_tokens in selected_abnormal_tokens:
                    cluster_data = abnormal_tokens[b, :, :][cluster_labels == cluster_id]
                    collected_cluster_data.append(cluster_data)
                # 合并各层数据并计算均值
                collected_cluster_data = torch.cat(collected_cluster_data, dim=0)
                cluster_center = torch.mean(collected_cluster_data, dim=0, keepdim=True)
                cluster_centers.append(cluster_center)

            # Normalize the cluster centers     合并所有聚类中心并计算总体均值
            cluster_centers = torch.cat(cluster_centers, dim=0)
            cluster_centers = torch.mean(cluster_centers, dim=0)    # 形状: [feature_dim]
            batch_cluster_centers.append(cluster_centers)
        # 堆叠所有样本的聚类中心并归一化
        batch_cluster_centers = torch.stack(batch_cluster_centers, dim=0)   # 形状: [B, feature_dim]
        batch_cluster_centers = F.normalize(batch_cluster_centers, dim=1)    # L2归一化

        return batch_cluster_centers

        # # preprocess
        # # compute the anomaly map
        # anomaly_map = torch.mean(torch.stack(anomaly_maps, dim=1), dim=1)
        # anomaly_map = torch.softmax(anomaly_map, dim=2)[:, :, 1] # B, L
        #
        # # compute the average multi-hierarchy patch embeddings
        # avg_patch_tokens = torch.mean(torch.stack(patch_tokens, dim=0), dim=0) # B, L, C
        #
        # # Initialize a list to store the centroids of clusters with the largest anomaly scores
        # cluster_centroids = []
        #
        # # loop across the batch size
        # for b in range(avg_patch_tokens.shape[0]):
        #     # step1: group features into clusters
        #     cluster_labels = self.cluster_performer.fit_predict(avg_patch_tokens[b, :, :].detach().cpu().numpy())
        #
        #     # step2: compute the anomaly scores for individual clusters via the anomaly map
        #     # Convert cluster labels back to tensor
        #     cluster_labels = torch.tensor(cluster_labels).to(avg_patch_tokens.device)
        #     cluster_anomaly_scores = {}
        #     for label in torch.unique(cluster_labels):
        #         cluster_indices = torch.where(cluster_labels == label)[0]
        #         cluster_anomaly_scores[label.item()] = anomaly_map[b, cluster_indices].mean().item()
        #
        #     # step3: select the cluster with the largest anomaly score and then compute its centroid by averaging the
        #     # corresponding avg_patch_tokens
        #     # Find the cluster with the largest anomaly score
        #     largest_anomaly_cluster = max(cluster_anomaly_scores, key=cluster_anomaly_scores.get)
        #
        #     # Get the indices of the tokens belonging to the largest anomaly cluster
        #     largest_anomaly_cluster_indices = torch.where(cluster_labels == largest_anomaly_cluster)[0]
        #
        #     # Compute the centroid of the largest anomaly cluster by averaging the corresponding avg_patch_tokens
        #     centroid = avg_patch_tokens[b, largest_anomaly_cluster_indices, :].mean(dim=0)
        #
        #     # Append the centroid to the list of cluster centroids
        #     cluster_centroids.append(centroid)
        #
        # # Convert the list of centroids to a tensor
        # cluster_centroids = torch.stack(cluster_centroids, dim=0)
        # cluster_centroids = F.normalize(cluster_centroids, dim=1)

        # return cluster_centroids

class AdaCLIP(nn.Module):
    def __init__(self, freeze_clip: CLIP, text_channel: int, visual_channel: int,
                 prompting_length: int, prompting_depth: int, prompting_branch: str, prompting_type: str,
                 use_hsf: bool, k_clusters: int,
                 output_layers: list, device: str, image_size: int):
        super(AdaCLIP, self).__init__()
        self.freeze_clip = freeze_clip

        self.visual = self.freeze_clip.visual
        self.transformer = self.freeze_clip.transformer
        self.token_embedding = self.freeze_clip.token_embedding
        self.positional_embedding = self.freeze_clip.positional_embedding
        self.ln_final = self.freeze_clip.ln_final
        self.text_projection = self.freeze_clip.text_projection
        self.attn_mask = self.freeze_clip.attn_mask

        self.output_layers = output_layers

        self.prompting_branch = prompting_branch
        self.prompting_type = prompting_type
        self.prompting_depth = prompting_depth
        self.prompting_length = prompting_length
        self.use_hsf = use_hsf
        self.k_clusters = k_clusters

        if 'L' in self.prompting_branch:
            self.enable_text_prompt = True
        else:
            self.enable_text_prompt = False

        if 'V' in self.prompting_branch:
            self.enable_visual_prompt = True
        else:
            self.enable_visual_prompt = False

        self.text_embedding_layer = TextEmbebddingLayer(fixed=(not self.enable_text_prompt))
        self.text_prompter = PromptLayer(text_channel, prompting_length, prompting_depth, is_text=True,
                                         prompting_type=prompting_type,
                                         enabled=self.enable_text_prompt)
        self.visual_prompter = PromptLayer(visual_channel, prompting_length, prompting_depth, is_text=False,
                                           prompting_type=prompting_type,
                                           enabled=self.enable_visual_prompt)

        self.patch_token_layer = ProjectLayer(
            visual_channel,
            text_channel,
            len(output_layers), stack=False, is_array=True
        )

        self.cls_token_layer = ProjectLayer(
            text_channel,
            text_channel,
            1, stack=False, is_array=False
        )

        if 'D' in self.prompting_type: # dynamic prompts
            self.dynamic_visual_prompt_generator = ProjectLayer(text_channel,
                                                                visual_channel,
                                                                prompting_length,
                                                                stack=True,
                                                                is_array=False)
            self.dynamic_text_prompt_generator = ProjectLayer(text_channel,
                                                              text_channel,
                                                              prompting_length,
                                                              stack=True,
                                                              is_array=False)

        if self.use_hsf:
            self.HSF = HybridSemanticFusion(k_clusters)

        self.image_size = image_size
        self.device = device

# 动态提示生成与设置
    def generate_and_set_dynamic_promtps(self, image):
        with torch.no_grad():
            # extract image features
            image_features, _ = self.visual.forward(image, self.output_layers)
    # 根据当前测试图像的特征（image_features）来生成自适应的提示
        dynamic_visual_prompts = self.dynamic_visual_prompt_generator(image_features)
        dynamic_text_prompts = self.dynamic_text_prompt_generator(image_features)

        self.visual_prompter.set_dynamic_prompts(dynamic_visual_prompts)
        self.text_prompter.set_dynamic_prompts(dynamic_text_prompts)

# 图像编码 ， 使用视觉编码器（ViT）和视觉提示器（Visual Prompter） 处理输入图像，提取全局特征和局部块特征。
    def encode_image(self, image):
        # image 输入：通常是 [batch_size, channels, height, width] 的张量
        x = image
        # 1. 输入图像预处理
        # to patches - whether to use dual patchnorm - https://arxiv.org/abs/2302.01327v1
        if self.visual.input_patchnorm:     # 输入补丁归一化   对每个补丁的像素值进行归一化后再做线性投影。
            # einops - rearrange(x, 'b c (h p1) (w p2) -> b (h w) (c p1 p2)')     “图像张量” 被转换为 “补丁序列”，每个元素是一个展平的补丁向量，方便后续的归一化和线性投影。
            x = x.reshape(x.shape[0], x.shape[1],
                          self.visual.grid_size[0],     # 网格高度（patch数量）
                          self.visual.patch_size[0],    # 每个patch的高度
                          self.visual.grid_size[1],     # 网格宽度（patch数量）
                          self.visual.patch_size[1])    # 每个patch的宽度
            x = x.permute(0, 2, 4, 1, 3, 5)         # 重排维度：[batch, grid_h, grid_w, channels, patch_h, patch_w]
            x = x.reshape(x.shape[0], self.visual.grid_size[0] * self.visual.grid_size[1], -1)      # 展平为 [batch, num_patches, features]
            x = self.visual.patchnorm_pre_ln(x)     # 对每个patch应用层归一化
            x = self.visual.conv1(x)    # 使用1x1卷积进行投影
        else:   # 标准ViT处理方式
            x = self.visual.conv1(x)  # 使用卷积将图像分块并投影：shape = [*, width, grid, grid]
            x = x.reshape(x.shape[0], x.shape[1], -1)  # 展平空间维度：shape = [*, width, grid ** 2]
            x = x.permute(0, 2, 1)  # 转置维度： shape = [*, grid ** 2, width]

        # class embeddings and positional embeddings
        # 2 .添加 [CLS] Token 和位置信息
        x = torch.cat(
            [self.visual.class_embedding.to(x.dtype) +          # [CLS] token 嵌入
             torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device),   # 创建一个全零张量，形状为。。。
             x], dim=1)  # 在序列开头拼接： shape = [*, grid ** 2 + 1, width]

        x = x + self.visual.positional_embedding.to(x.dtype)    # 为每个位置添加可学习的位置信息

        # 3.可选的patch dropout     a patch_dropout of 0. would mean it is disabled and this function would do nothing but return what was passed in
        x = self.visual.patch_dropout(x)     # 可选的patch dropout（随机丢弃一些图像块）
        x = self.visual.ln_pre(x)   # 预处理层归一化

        patch_embedding = x      # 保存patch嵌入（用于后续分析或可视化）    [batch, num_patches + 1, hidden_dim]

        # 调整维度顺序以适应Transformer：从 [batch, seq_len, dim] 变为 [seq_len, batch, dim]
        x = x.permute(1, 0, 2)  # NLD -> LND

        patch_tokens = []       # 初始化列表来存储中间层的patch token特征

        # 4. Transformer 处理
    #  集成了可学习的视觉提示器（self.visual_prompter）  ，在每一个Transformer层（r）中，视觉提示器会介入并修改注意力计算过程
        for indx, r in enumerate(self.visual.transformer.resblocks):
            x, tokens, attn_tmp = self.visual_prompter(r, indx, x, k_x=None, v_x=None, attn_mask=None)

            if (indx + 1) in self.output_layers:     # 如果当前层是指定的输出层，保存该层的token特征
                patch_tokens.append(tokens)

        x = x.permute(1, 0, 2)  # LND -> NLD    恢复维度顺序：从 [seq_len, batch, dim] 变回 [batch, seq_len, dim]
        patch_tokens = [patch_tokens[t].permute(1, 0, 2) for t in range(len(patch_tokens))]  # LND -> NLD   调整所有保存的patch token的维度顺序
        # 5. 注意力池化和全局池化
        if self.visual.attn_pool is not None:
            x = self.visual.attn_pool(x)    # 使用注意力机制进行池化
            x = self.visual.ln_post(x)      # 应用层归一化
            pooled, tokens = self.visual._global_pool(x)     # 全局池化获取[CLS] token
        else:
            pooled, tokens = self.visual._global_pool(x)
            pooled = self.visual.ln_post(pooled)

        # 6. 将特征投影到最终空间
        if self.visual.proj is not None:
            pooled = pooled @ self.visual.proj  # 线性投影

        return pooled, patch_tokens, patch_embedding    # 全局图像特征向量（[CLS] token），局部图像块特征列表， 图像块嵌入

# 将视觉特征投影到与文本特征对齐的空间，并进行归一化处理
    def proj_visual_tokens(self, image_features, patch_tokens):

        # for patch tokens  处理局部图像块特征
        proj_patch_tokens = self.patch_token_layer(patch_tokens)     # 使用投影层将patch tokens映射到目标空间
        for layer in range(len(proj_patch_tokens)):      # 对每一层的patch tokens进行L2归一化
            #proj_patch_tokens[layer] /= proj_patch_tokens[layer].norm(dim=-1, keepdim=True)
            proj_patch_tokens[layer] = proj_patch_tokens[layer] / proj_patch_tokens[layer].norm(dim=-1, keepdim=True)    # 归一化后，每个patch特征向量的模长为1

        # for cls tokens    处理全局图像特征
        proj_cls_tokens = self.cls_token_layer(image_features)[0]   # 使用投影层将CLS token映射到目标空间
        proj_cls_tokens = proj_cls_tokens / proj_cls_tokens.norm(dim=-1, keepdim=True)  # 对CLS token进行L2归一化
        # 返回投影并归一化后的特征
        return proj_cls_tokens, proj_patch_tokens

    def encode_text(self, text):
        cast_dtype = self.transformer.get_cast_dtype()

        x = self.token_embedding(text).to(cast_dtype)  # [batch_size, n_ctx, d_model]

        x = x + self.positional_embedding.to(cast_dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND

        for indx, r in enumerate(self.transformer.resblocks):
            # add prompt here   在每一个Transformer层（r）中集成了可学习的文本提示器（self.text_prompter）
            x, attn_tmp = self.text_prompter(r, indx, x, k_x=None, v_x=None, attn_mask=self.attn_mask)

        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x)  # [batch_size, n_ctx, transformer.width]

        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection
        return x
# 计算视觉特征和文本特征之间的相似度，并生成异常检测所需的热力图和分数
    def visual_text_similarity(self, image_feature, patch_token, text_feature, aggregation):
        anomaly_maps = []   # 存储各层的异常热力图
    #  计算各层的patch-level相似度（异常热力图）
        for layer in range(len(patch_token)):    # 计算每个patch与文本特征的相似度（放大100倍便于后续处理）
            anomaly_map = (100.0 * patch_token[layer] @ text_feature)
            anomaly_maps.append(anomaly_map)     # 形状: [B, num_patches, 2] ， 2表示正常和异常两个状态

        if self.use_hsf:
            alpha = 0.2     # 融合权重
            clustered_feature = self.HSF.forward(patch_token, anomaly_maps)     # HSF 特征聚类
            # 融合聚类特征和全局图像特征
            cur_image_feature = alpha * clustered_feature + (1 - alpha) * image_feature
            cur_image_feature = F.normalize(cur_image_feature, dim=1)       # L2归一化
        else:
            cur_image_feature = image_feature   # 直接使用全局特征
    # 计算全局图像特征与文本特征的相似度
        anomaly_score = (100.0 * cur_image_feature.unsqueeze(1) @ text_feature)
        anomaly_score = anomaly_score.squeeze(1)        # 移除多余的维度
        anomaly_score = torch.softmax(anomaly_score, dim=1)     # 转换为概率分布
                    # 形状: [B, 2]  表示正常和异常的概率
        # NOTE: this bilinear interpolation is not unreproducible and may occasionally lead to unstable ZSAD performance.
    # 将patch序列转换为2D热力图并进行上采样
        for i in range(len(anomaly_maps)):
            B, L, C = anomaly_maps[i].shape     # [batch, num_patches, 2]
            H = int(np.sqrt(L))      # 原始特征图的高度
            # 重塑为2D格式并调整通道顺序
            anomaly_maps[i] = anomaly_maps[i].permute(0, 2, 1).view(B, 2, H, H)
            # 双线性插值到原始图像尺寸
            anomaly_maps[i] = F.interpolate(anomaly_maps[i], size=self.image_size, mode='bilinear', align_corners=True)

        if aggregation: # in the test stage, we firstly aggregate logits from all hierarchies and then do the softmax normalization  测试阶段：先聚合再归一化
            anomaly_map = torch.mean(torch.stack(anomaly_maps, dim=1), dim=1)        # 平均所有层的热力图
            anomaly_map = torch.softmax(anomaly_map, dim=1)                          # 整体归一化
            anomaly_map = (anomaly_map[:, 1:, :, :] + 1 - anomaly_map[:, 0:1, :, :]) / 2.0       # 将异常概率映射转换为异常分数
            anomaly_score = anomaly_score[:, 1]                                 # 只取异常概率
            return anomaly_map, anomaly_score
        else: # otherwise, we do the softmax normalization for individual hierarchies       训练阶段：先归一化再保持分层
            for i in range(len(anomaly_maps)):
                anomaly_maps[i] = torch.softmax(anomaly_maps[i], dim=1)
            return anomaly_maps, anomaly_score

# 同时提取并投影图像的视觉特征和类别名称的文本特征
    def extract_feat(self, image, cls_name):
        if 'D' in self.prompting_type:
            self.generate_and_set_dynamic_promtps(image) # generate and set dynamic prompts for corresponding prompters

        if self.enable_visual_prompt:
            image_features, patch_tokens, _ = self.encode_image(image)
        else:
            with torch.no_grad():   # 节省资源并防止图像编码器的参数被更新
                image_features, patch_tokens, _ = self.encode_image(image)

        if self.enable_text_prompt:
            text_features = self.text_embedding_layer(self, cls_name, self.device)
        else:
            with torch.no_grad():
                text_features = self.text_embedding_layer(self, cls_name, self.device)

        #  视觉特征投影到文本空间
        proj_cls_tokens, proj_patch_tokens = self.proj_visual_tokens(image_features, patch_tokens)

        return proj_cls_tokens, proj_patch_tokens, text_features

    @torch.amp.autocast('cuda')
    def forward(self, image, cls_name, aggregation=True):
        # extract features for images and texts
        image_features, patch_tokens, text_features = self.extract_feat(image, cls_name)
        anomaly_map, anomaly_score = self.visual_text_similarity(image_features, patch_tokens, text_features, aggregation)

        if aggregation:      #聚合模式
            anomaly_map = anomaly_map       # tensor
            anomaly_score = anomaly_score
            anomaly_map = anomaly_map.squeeze(1)

            return anomaly_map, anomaly_score
        else:
            anomaly_maps = anomaly_map      # list
            anomaly_score = anomaly_score

            return anomaly_maps, anomaly_score

