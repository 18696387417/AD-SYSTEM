import cv2
import torchvision.transforms as transforms
from scipy.ndimage import gaussian_filter

# Import loss and tools only if available (training mode)
try:
    from loss import FocalLoss, BinaryDiceLoss
    from tools import visualization, calculate_metric, calculate_average_metric
    _TRAINING_AVAILABLE = True
except ImportError:
    _TRAINING_AVAILABLE = False

from .adaclip import *
from .custom_clip import create_model_and_transforms        #加载和配置CLIP模型


class AdaCLIP_Trainer(nn.Module):
    def __init__(
            self,
            # clip-related
            backbone, feat_list, input_dim, output_dim,

            # learning-related
            learning_rate, device, image_size,

            # model settings
            prompting_depth=3, prompting_length=2,
            prompting_branch='VL', prompting_type='SD',
            use_hsf=True, k_clusters=20,
    ):

        super(AdaCLIP_Trainer, self).__init__()

        self.device = device
        self.feat_list = feat_list
        self.image_size = image_size
        self.prompting_branch = prompting_branch
        self.prompting_type = prompting_type

        # Initialize loss functions only if training is available
        if _TRAINING_AVAILABLE:
            self.loss_focal = FocalLoss()           # 分类问题中类别不平衡
            self.loss_dice = BinaryDiceLoss()       # 图像分割，特别适合处理前景/背景面积不平衡的情况
        else:
            self.loss_focal = None
            self.loss_dice = None

        ########### different model choices
        freeze_clip, _, self.preprocess = create_model_and_transforms(backbone, image_size,     # 加载预训练的CLIP模型及其官方的预处理流程
                                                                      pretrained='openai')
        freeze_clip  = freeze_clip.to(device)
        freeze_clip.eval()                      # 将CLIP模型设置为评估模式，并冻结其所有参数。不对原始CLIP进行微调。

        self.clip_model = AdaCLIP(freeze_clip=freeze_clip,      # 创建AdaCLIP模型,将冻结的CLIP模型作为参数传入
                                  text_channel=output_dim,      # 文本和视觉特征的维度
                                  visual_channel=input_dim,
                                  prompting_length=prompting_length,
                                  prompting_depth=prompting_depth,
                                  prompting_branch=prompting_branch,    # V L
                                  prompting_type=prompting_type,
                                  use_hsf=use_hsf,
                                  k_clusters=k_clusters,
                                  output_layers=feat_list,
                                  device=device,
                                  image_size=image_size).to(device)

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),    # 输入图像的较短边缩放到 image_size，同时保持原始图像的宽高比
            transforms.CenterCrop(image_size),              # 在第一步缩放后的图像正中心，裁剪出一个大小为 (image_size, image_size) 的正方形区域。
            transforms.ToTensor()
        ])      # 无论输入图像尺寸和比例如何，都会输出一个固定尺寸 (image_size, image_size) 的、归一化到 [0, 1] 的张量。

# 修改CLIP模型自带的预处理流程
        self.preprocess.transforms[0] = transforms.Resize(size=(image_size, image_size),    # 将图像拉伸（挤压）到一个正方形
                                                          interpolation=transforms.InterpolationMode.BICUBIC,   # 双三次插值
                                                          max_size=None)

        self.preprocess.transforms[1] = transforms.CenterCrop(size=(image_size, image_size))

        # update parameters
        self.learnable_paramter_list = [        # 所有需要更新的模块
            'text_prompter',
            'visual_prompter',
            'patch_token_layer',
            'cls_token_layer',
            'dynamic_visual_prompt_generator',
            'dynamic_text_prompt_generator'
        ]
        self.params_to_update = []      # 只包含 Prompt 模块的可学习参数，CLIP backbone 的其他参数都不会更新。
        for name, param in self.clip_model.named_parameters():
            # print(name)
            for update_name in self.learnable_paramter_list:        # 循环遍历所有参数，只将名称中包含列表中字符串的参数加入到 self.params_to_update
                if update_name in name:
                    # print(f'updated parameters--{name}: {update_name}')
                    self.params_to_update.append(param)

        # build the optimizer           优化器（AdamW）只对这些参数进行优化。这极大地减少了训练开销，是参数高效微调（PEFT） 的典型实现
        self.optimizer = torch.optim.AdamW(self.params_to_update, lr=learning_rate, betas=(0.5, 0.999))

    def save(self, path):
        self.save_dict = {}
        for param, value in self.state_dict().items():
            for update_name in self.learnable_paramter_list:        # 保存那些可学习的参数（即 self.learnable_paramter_list 中的参数）。
                if update_name in param:
                    # print(f'{param}: {update_name}')
                    self.save_dict[param] = value
                    break

        torch.save(self.save_dict, path)

    def load(self, path):   # 加载权重
        self.load_state_dict(torch.load(path, map_location=self.device), strict=False)  # strict=False ，只加载了部分参数，其他参数（冻结的CLIP）不需要加载

    def train_one_batch(self, items):
        if not _TRAINING_AVAILABLE:
            raise RuntimeError("Training functionality not available. Missing dependencies: loss.py and tools/")
        
        image = items['img'].to(self.device)
        cls_name = items['cls_name']

        # pixel level
        anomaly_map, anomaly_score = self.clip_model(image, cls_name, aggregation=False)    # 输入图像和类别名，得到像素级异常热力图和图像级异常分数。

        if not isinstance(anomaly_map, list):       # 列表格式
            anomaly_map = [anomaly_map]

        # losses
        gt = items['img_mask'].to(self.device)  # 像素级GT
        gt = gt.squeeze()

        gt[gt > 0.5] = 1
        gt[gt <= 0.5] = 0

        is_anomaly = items['anomaly'].to(self.device)   # 图像级GT
        is_anomaly[is_anomaly > 0.5] = 1
        is_anomaly[is_anomaly <= 0.5] = 0
        loss = 0

        # classification loss   分类损失 Focal loss   计算图像级预测 anomaly_score 和图像级标签 is_anomaly 之间的损失。
        classification_loss = self.loss_focal(anomaly_score, is_anomaly.unsqueeze(1))
        loss += classification_loss

        # seg loss      focal loss + dice loss   计算像素级预测 anomaly_map 和像素级标签 gt 之间的损失。Dice Loss尤其擅长处理分割中前景像素远少于背景像素的情况
        seg_loss = 0
        # 对每个Transformer层的热力图都计算Dice Loss
        for am, in zip(anomaly_map):                                                        #  异常热力图结构: [B, 2, H, W]   通道0: 正常类概率 | 通道1: 异常类概率
            seg_loss += (self.loss_focal(am, gt) + self.loss_dice(am[:, 1, :, :], gt) +     # 让异常通道响应与真实缺陷区域重叠
                         self.loss_dice(am[:, 0, :, :], 1-gt))                              # 让正常通道响应与真实正常区域重叠

        loss += seg_loss

        # 反向传播与优化
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss

    def train_epoch(self, loader):
        if not _TRAINING_AVAILABLE:
            raise RuntimeError("Training functionality not available. Missing dependencies: loss.py and tools/")
        
        self.clip_model.train()
        loss_list = []
        for items in loader:
            loss = self.train_one_batch(items)
            loss_list.append(loss.item())

        return np.mean(loss_list)

    @torch.no_grad()
    def evaluation(self, dataloader, obj_list, save_fig, save_fig_dir=None):
        self.clip_model.eval()      # 评估模式

        results = {}
        results['cls_names'] = []
        results['imgs_gts'] = []
        results['anomaly_scores'] = []
        results['imgs_masks'] = []
        results['anomaly_maps'] = []
        results['imgs'] = []
        results['names'] = []

        with torch.no_grad(), torch.cuda.amp.autocast():    # # 禁用梯度，启用混合精度加速
            image_indx = 0
            for indx, items in enumerate(dataloader):
                if save_fig:                        # 读取并调整图像大小，存储图像路径和名称
                    path = items['img_path']
                    for _path in path:
                        vis_image = cv2.resize(cv2.imread(_path), (self.image_size, self.image_size))
                        results['imgs'].append(vis_image)
                    cls_name = items['cls_name']
                    for _cls_name in cls_name:
                        image_indx += 1
                        results['names'].append('{:}-{:03d}'.format(_cls_name, image_indx))

                image = items['img'].to(self.device)
                cls_name = items['cls_name']
                results['cls_names'].extend(cls_name)
                gt_mask = items['img_mask']             # # 真实掩码（用于像素级评估）
                gt_mask[gt_mask > 0.5], gt_mask[gt_mask <= 0.5] = 1, 0

                for _gt_mask in gt_mask:
                    results['imgs_masks'].append(_gt_mask.squeeze(0).numpy())  # px

                # pixel level       aggregation=True 说明模型会将像素级的异常信息（来自 anomaly_map）聚合为一个整体的图像异常分数（anomaly_score）
                anomaly_map, anomaly_score = self.clip_model(image, cls_name, aggregation=True)

                anomaly_map = anomaly_map.cpu().numpy()         # 移至CPU并转为numpy数组
                anomaly_score = anomaly_score.cpu().numpy()

                for _anomaly_map, _anomaly_score in zip(anomaly_map, anomaly_score):
                    _anomaly_map = gaussian_filter(_anomaly_map, sigma=4)            # 对异常图应用高斯滤波（平滑处理）
                    results['anomaly_maps'].append(_anomaly_map)
                    results['anomaly_scores'].append(_anomaly_score)

                is_anomaly = np.array(items['anomaly'])
                for _is_anomaly in is_anomaly:
                    results['imgs_gts'].append(_is_anomaly)

        # visualization
        if save_fig:
            print('saving fig.....')
            visualization.plot_sample_cv2(
                results['names'],
                results['imgs'],
                {'AdaCLIP': results['anomaly_maps']},
                results['imgs_masks'],
                save_fig_dir
            )
        # 计算每个类别的评估指标
        metric_dict = dict()
        for obj in obj_list:
            metric_dict[obj] = dict()

        for obj in obj_list:
            metric = calculate_metric(results, obj)
            obj_full_name = f'{obj}'
            metric_dict[obj_full_name] = metric
    #  计算平均指标
        metric_dict['Average'] = calculate_average_metric(metric_dict)

        return metric_dict

