# 异常检测系统后端 (FastAPI)

本项目是一个多模型异常检测系统的后端服务，基于 **FastAPI** 构建，支持 **PNI** 和 **AdaCLIP** 两种异常检测算法。系统采用模块化设计，易于扩展新的检测模型。

## 🚀 快速启动

### 后端启动
```powershell
# 进入后端目录
cd backend_fastapi

# 激活虚拟环境
.\.venv\Scripts\activate

# 启动服务
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 前端启动
```bash
# 进入前端目录
cd anomaly-detection-frontend

# 启动开发服务器
npm run dev
```

🔍 两个模型的根本差异
1. 异常分数计算逻辑完全不同
（1）PNI (DenseNet201) 的评分逻辑：
# 基于特征距离的多尺度评分
patchcore_score = compute_distance(patch_features, normal_embeddings)
nb_score = compute_distance(neighborhood_features, normal_embeddings)
coor_score = compute_coordinate_distance(...)
# 原始距离分数，越大越异常
# 范围：通常 0-10+，严重异常可能>20

（2）AdaCLIP 的评分逻辑：
# 基于学习的prompt相似度
anomaly_score = model.forward(image, class_name)
# 使用softmax/sigmoid归一化
# 范围：0-1，已内置归一化

2. 异常图生成方式不同
（1）PNI的热力图：
多个分数图（patchcore, nb, coor）加权融合
使用高斯滤波平滑
基于欧氏距离，边界可能模糊

（2）AdaCLIP的热力图：
基于学习的语义分割
Patch-level的精确定位
训练时学习了异常模式，边界更清晰

3. 为什么AdaCLIP更清晰？
AdaCLIP是监督学习的模型（在MVTec等数据集上训练过），专门学习了：
异常的语义特征
精确的边界定位
正常vs异常的判别能力

PNI是无监督方法（只用正常样本），基于：
特征距离统计
邻域一致性
没有学习异常的具体模式



---

## 📁 项目结构

```
backend_fastapi/
├── app/
│   ├── main.py                      # FastAPI应用入口
│   ├── config.py                    # 配置加载
│   ├── routers/
│   │   └── detection.py             # 检测API路由
│   └── services/
│       ├── base.py                  # 检测器接口定义
│       ├── registry.py              # 模型注册与工厂
│       ├── pni/                     # ✅ PNI检测器（完整实现）
│       │   ├── detector.py          # PNI检测器主类
│       │   ├── common/              # 核心工具模块
│       │   │   ├── backbones.py     # 神经网络骨干
│       │   │   ├── embedding.py     # 特征嵌入生成
│       │   │   └── image_processing.py  # 图像处理工具
│       │   ├── data/
│       │   │   └── transforms.py    # 数据变换
│       │   └── learning/
│       │       └── model.py         # 分布模型
│       └── adaclip/                 # ✅ AdaCLIP检测器（完整实现）
│           ├── detector.py          # AdaCLIP检测器主类
│           └── clip_modules/        # AdaCLIP核心模块
│               ├── adaclip.py       # AdaCLIP模型
│               ├── trainer.py       # 训练器（含推理）
│               ├── custom_clip.py   # 自定义CLIP实现
│               ├── clip_model.py    # CLIP模型定义
│               ├── transformer.py   # Transformer层
│               ├── tokenizer.py     # 分词器
│               └── ...
├── model_configs/                   # CLIP模型架构配置
│   └── ViT-L-14-336.json           # ViT-Large配置
├── model_store/                     # 模型权重存储
│   ├── DN201/                       # PNI模型文件
│   │   ├── best_model_dp4_dcs2048_n10.pt
│   │   ├── dist_coreset_index_2048.faiss
│   │   └── ...
│   └── CLIP/                        # AdaCLIP模型文件
│       └── 0s-pretrained-['mvtec', 'colondb']-ViT-L-14-336-SD-VL-D4-L5-HSF-K20_best.pth
├── models.yaml                      # 模型配置文件
├── requirements.txt                 # Python依赖
└── test_adaclip.py                 # AdaCLIP集成测试

---

## 🛠️ 安装与配置

### 1. 环境准备

```powershell
# 创建虚拟环境
python -m venv .venv

# 激活虚拟环境 (Windows)
.\.venv\Scripts\activate

# 激活虚拟环境 (Linux/macOS)
source .venv/bin/activate
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置模型

编辑 `models.yaml` 文件配置可用模型：

```yaml
models:
  # PNI 检测器
  dn201_default:
    display_name: "DenseNet201 Default"
    implementation: "pni"
    checkpoint_path: "./model_store/DN201/best_model_dp4_dcs2048_n10.pt"
    embedding_dir: "./model_store/DN201"
    device: null  # null=自动选择, "cuda:0"=指定GPU, "cpu"=使用CPU

  # AdaCLIP 检测器
  adaclip_mvtec:
    display_name: "AdaCLIP (Universal)"
    implementation: "clip"
    checkpoint_path: "./model_store/CLIP/0s-pretrained-['mvtec', 'colondb']-ViT-L-14-336-SD-VL-D4-L5-HSF-K20_best.pth"
    embedding_dir: null
    device: null
    extra:
      clip_model: "ViT-L-14-336"
      image_size: 518
      category: "object"
      prompting_depth: 4
      prompting_length: 5
      prompting_branch: "VL"
      prompting_type: "SD"
      use_hsf: true
      k_clusters: 20
```

### 4. 准备模型文件

确保模型文件在正确的目录：

```
model_store/
├── DN201/
│   ├── best_model_dp4_dcs2048_n10.pt      # PNI主模型
│   ├── dist_coreset_index_2048.faiss       # 距离coreset索引
│   ├── embedding_coreset_index_*.faiss     # 特征索引
│   └── coor_model_*.npy                    # 坐标分布模型
└── CLIP/
    └── 0s-pretrained-*.pth                 # AdaCLIP权重
```

---

## 📡 API 接口

### 获取模型列表

```http
GET /api/models
```

**响应示例：**
```json
{
  "models": [
    {
      "model_id": "dn201_default",
      "display_name": "DenseNet201 Default",
      "implementation": "pni"
    },
    {
      "model_id": "adaclip_mvtec",
      "display_name": "AdaCLIP (Universal)",
      "implementation": "clip"
    }
  ]
}
```

### 图像异常检测

```http
POST /api/detect/{model_id}
Content-Type: multipart/form-data

file: <图像文件>
```

**参数说明：**
- `model_id`: 模型ID（从 `/api/models` 获取）
- `file`: 上传的图像文件

**响应示例：**
```json
{
  "model_id": "adaclip_mvtec",
  "display_name": "AdaCLIP (Universal)",
  "scores": {
    "image_combined": 0.0331,
    "image_patchcore": 0.0314,
    "image_nb": 0.0298,
    "image_coor": 0.0281
  },
  "heatmaps": {
    "combined": "<Base64编码的PNG图像>",
    "patchcore": "<Base64编码的PNG图像>",
    "nb": "<Base64编码的PNG图像>",
    "coor": "<Base64编码的PNG图像>"
  },
  "overlay": "<Base64编码的叠加图像>"
}
```

---

## 🎯 支持的检测算法

### 1. PNI (Position and Neighborhood Information)

**特点：**
- 基于 DenseNet201 骨干网络
- 使用 PatchCore 特征提取
- FAISS 索引加速最近邻搜索
- 多尺度分数融合（PatchCore + NB + Coordinate）

**适用场景：**
- 工业缺陷检测
- 纹理异常识别
- 需要精确定位的场景

**训练数据：** 特定类别数据集

### 2. AdaCLIP (Adaptive CLIP for Anomaly Detection)

**特点：**
- 基于 ViT-L/14@336px 架构
- 零样本检测能力
- 可学习的视觉和文本提示（Learnable Prompts）
- 混合语义融合（HSF）与聚类
- 多层特征聚合

**适用场景：**
- 通用物体异常检测
- 无需针对性训练的快速部署
- 医学图像异常检测
- 跨域检测任务

**训练数据：** MVTec AD + ColonDB

---

## 🔧 扩展新模型

### 步骤1: 实现检测器

在 `app/services/` 下创建新的模块目录，实现 `AnomalyDetector` 接口：

```python
# app/services/my_detector/detector.py
from ..base import AnomalyDetector, DetectionResult

class MyDetector(AnomalyDetector):
    def __init__(self, *, model_id, display_name, checkpoint_path, 
                 embedding_dir, device, extra):
        # 初始化模型
        pass
    
    def predict(self, image_bytes: bytes) -> DetectionResult:
        # 实现检测逻辑
        pass
```

### 步骤2: 注册模型

在 `app/services/registry.py` 中注册：

```python
from .my_detector import MyDetector

FACTORY_MAP = {
    "pni": PNIDetector,
    "clip": AdaCLIPDetector,
    "my_model": MyDetector,  # 新增
}
```

### 步骤3: 配置模型

在 `models.yaml` 中添加配置：

```yaml
models:
  my_model_id:
    display_name: "My Custom Model"
    implementation: "my_model"
    checkpoint_path: "./model_store/my_model/model.pt"
    embedding_dir: "./model_store/my_model"
    device: null
    extra: {}
```

### 步骤4: 重启服务

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## 🧪 测试

### 运行AdaCLIP集成测试

```bash
python test_adaclip.py
```

**预期输出：**
```
============================================================
AdaCLIP Integration Test
============================================================
✓ Detector initialized successfully!
✓ Model attributes verified!
✓ Model components verified!
✓ Inference completed successfully!
✅ ALL TESTS PASSED!
```

### 手动API测试

```bash
# 获取模型列表
curl http://localhost:8000/api/models

# 检测图像
curl -X POST http://localhost:8000/api/detect/adaclip_mvtec \
  -F "file=@test_image.jpg"
```

---

## 📦 Docker部署（可选）

```dockerfile
# Dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**构建并运行：**
```bash
docker build -t anomaly-detection-backend .
docker run -p 8000:8000 -v ./model_store:/app/model_store anomaly-detection-backend
```

---

## 🐛 常见问题

### 1. 模型加载失败
- 检查 `models.yaml` 中的路径是否正确
- 确认模型文件完整且未损坏
- 查看终端错误日志

### 2. CUDA相关警告
- 如果没有GPU，警告可以忽略（自动使用CPU）
- 如需使用GPU，在 `models.yaml` 中设置 `device: "cuda:0"`

### 3. 内存不足
- 减少批量大小（如果支持）
- 使用较小的模型
- 增加系统虚拟内存

### 4. 端口被占用
- 更改端口：`uvicorn app.main:app --port 8001`
- 或关闭占用端口的程序

---

## 📚 技术栈

- **Web框架**: FastAPI 0.110+
- **深度学习**: PyTorch 2.3.1
- **图像处理**: OpenCV, Pillow
- **特征索引**: FAISS
- **配置管理**: PyYAML
- **CLIP模型**: OpenAI CLIP

---

## 🤝 与前端集成

前端项目位于 `anomaly-detection-frontend/`，基于 Vue 3 + Element Plus。

**集成步骤：**
1. 后端启动在 `http://localhost:8000`
2. 前端通过 API 获取模型列表
3. 用户上传图像并选择模型
4. 前端展示检测结果（分数、热力图、叠加图）

**前端配置示例：**
```javascript
// api/api.js
const API_BASE = 'http://localhost:8000/api'

export async function getModels() {
  const response = await fetch(`${API_BASE}/models`)
  return response.json()
}

export async function detectAnomaly(modelId, file) {
  const formData = new FormData()
  formData.append('file', file)
  const response = await fetch(`${API_BASE}/detect/${modelId}`, {
    method: 'POST',
    body: formData
  })
  return response.json()
}
```

---

## 📝 更新日志

### v1.0.0 (2025-11-19)
- ✅ 完整的模块化架构
- ✅ PNI检测器集成（DenseNet201）
- ✅ AdaCLIP检测器集成（零样本）
- ✅ 统一的API接口
- ✅ 模型配置文件支持
- ✅ 完整的代码文档

---

## 📄 许可证

本项目基于原始PNI和AdaCLIP项目进行整合和适配。

---

## 👥 致谢

- **PNI项目**: 提供了位置和邻域信息的异常检测方法
- **AdaCLIP项目**: 提供了基于CLIP的自适应异常检测实现
- **OpenAI CLIP**: 提供了强大的视觉-语言预训练模型

---

**项目维护**: AD-SYSTEM Team  
**最后更新**: 2025-11-19

