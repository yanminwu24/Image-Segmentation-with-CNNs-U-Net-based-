# 医学图像分割项目 - 基于 U-Net 的骨骼X光分割

## 📋 项目概述

这是一个基于深度学习的医学图像分割项目，使用 **U-Net 卷积神经网络**从膝关节X光图像中自动分割骨骼结构（胫骨或股骨）。该项目实现了完整的训练、验证和测试流程，适用于医学影像自动化分析。

### 🎯 项目目标
- 从X光图像中自动识别并分割特定骨骼结构
- 使用深度学习实现像素级的精确分割
- 评估模型性能并生成可视化结果

### 🏆 模型性能
- **验证集 Dice Score**: 97.89%
- **架构**: U-Net (7层编码器-解码器)
- **损失函数**: BCE Loss + Dice Loss
- **优化器**: Adam (lr=0.001, weight_decay=1e-5)

---

## 🗂️ 项目结构

```
Image Segmentation with CNNs (U-Net based)/
├── main.py                    # 主训练脚本
├── evaluate.py                # 测试集评估脚本
├── args.py                    # 命令行参数配置
├── model.py                   # U-Net模型定义
├── dataset.py                 # 数据集加载类
├── trainer.py                 # 训练循环逻辑
├── utils.py                   # 工具函数（Dice Loss/Score）
├── README.md                  # 项目文档（本文件）
├── data/                      # 数据目录
│   ├── xrays/                # X光原始图像 (150张)
│   ├── masks/                # 分割标注图像 (100张)
│   └── CSVs/                 # 数据集划分文件
│       ├── train.csv         # 训练集 (81张)
│       ├── val.csv           # 验证集 (21张)
│       ├── test.csv          # 测试集 (51张)
│       └── dataset.csv       # 完整数据集信息
└── session/                   # 训练输出目录
    ├── best_model.pth        # 最佳模型权重
    ├── pred_masks/           # 测试集预测掩码
    └── overlays/             # 可视化叠加图像
```

---

## 📄 文件详解

### 1. **main.py** - 主训练入口
**作用**: 项目的主入口文件，负责整个训练流程的编排

**主要功能**:
- 读取训练/验证集 CSV 文件
- 构建 `KneeSegDataset` 数据集对象
- 创建 PyTorch `DataLoader` 用于批量加载
- 初始化 U-Net 模型
- 调用训练函数并保存最佳模型

**关键代码流程**:
```python
1. 解析命令行参数 (args.py)
2. 加载 train.csv 和 val.csv
3. 创建训练/验证数据集
4. 设置 GPU/CPU 设备
5. 初始化 UNetLext 模型
6. 调用 train_model() 开始训练
```

**使用方法**:
```bash
python main.py -epochs 20 -batch_size 16 -lr 0.001
```

---

### 2. **args.py** - 参数配置
**作用**: 定义所有可配置的训练超参数

**可配置参数**:
| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `-csv_dir` | str | `data/CSVs` | CSV文件目录 |
| `-batch_size` | int | 16 | 批次大小 (16/32/64) |
| `-lr` | float | 0.001 | 学习率 |
| `-wd` | float | 1e-5 | 权重衰减 |
| `-epochs` | float | 10 | 训练轮数 |
| `-out_dir` | str | `session` | 输出目录 |

**示例**:
```python
args = get_args()
print(args.batch_size)  # 16
print(args.lr)          # 0.001
```

---

### 3. **model.py** - U-Net 模型定义
**作用**: 实现可配置的 U-Net 编码器-解码器架构

**核心组件**:

#### 3.1 `Encoder` 类
- **功能**: 下采样路径，提取特征
- **操作**: 
  - 多层 3×3 卷积 + BatchNorm + 激活函数
  - MaxPooling (2×2) 降低分辨率
- **输出**: (处理后的特征, 池化后的特征)

#### 3.2 `Decoder` 类
- **功能**: 上采样路径，恢复分辨率
- **操作**:
  - 双线性插值上采样
  - 与编码器对应层的特征连接（Skip Connection）
  - 3×3 卷积融合特征

#### 3.3 `UNetLext` 类
- **功能**: 完整的 U-Net 模型
- **参数**:
  - `basic_width=32`: 基础通道数
  - `depth=7`: 网络深度（层数）
  - `center_depth=2`: 中心层深度
  - `input_channels=1`: 输入通道（灰度图）
  - `output_channels=1`: 输出通道（单类分割）
  - `convolution='regular'`: 卷积类型
  - `activation='relu'`: 激活函数

**网络架构**:
```
输入 (1, H, W)
    ↓
Encoder1 (32通道)  ←──────┐
    ↓ MaxPool             │
Encoder2 (64通道)  ←────┐ │
    ↓ MaxPool           │ │
Encoder3 (128通道) ←──┐ │ │
    ↓ MaxPool         │ │ │
    ...               │ │ │ Skip
Center (中心层)       │ │ │ Connections
    ↑ Upsample        │ │ │
Decoder3 ─────────────┘ │ │
    ↑ Upsample          │ │
Decoder2 ───────────────┘ │
    ↑ Upsample            │
Decoder1 ─────────────────┘
    ↓
1×1 Conv (mixer)
    ↓
输出 (1, H, W) - Logits
```

---

### 4. **dataset.py** - 数据集类
**作用**: 定义自定义数据集类，负责加载和预处理图像

**KneeSegDataset 类详解**:

#### 初始化参数:
- `df`: pandas DataFrame，包含图像路径信息
- `img_col`: 图像路径列名（默认 "xray_path"）
- `mask_col`: 掩码路径列名（默认 "mask_path"）
- `root_dir`: 可选的根目录前缀
- `has_mask`: 是否包含标注（训练/验证=True，测试=False）
- `transform`: 可选的数据增强函数

#### 核心方法:

**`_read_grayscale_image(path)`**:
```python
功能: 读取灰度X光图像
处理流程:
1. cv2.imread() 读取灰度图
2. 归一化到 [0, 1] (uint8 → float32)
3. 添加通道维度: (H,W) → (1,H,W)
4. 返回 numpy 数组
```

**`_read_mask(path)`**:
```python
功能: 读取二值分割掩码
处理流程:
1. cv2.imread() 读取灰度图
2. 二值化: >0 的像素为前景 (1)，否则为背景 (0)
3. 添加通道维度: (H,W) → (1,H,W)
4. 返回 numpy 数组
```

**`__getitem__(idx)`**:
```python
功能: 获取单个样本
返回值: 
{
    "image": torch.Tensor (1,H,W),  # X光图像
    "mask": torch.Tensor (1,H,W)    # 分割掩码（可选）
}
```

**使用示例**:
```python
import pandas as pd
from dataset import KneeSegDataset

df_train = pd.read_csv('data/CSVs/train.csv')
dataset = KneeSegDataset(
    df=df_train,
    img_col='xrays',
    mask_col='masks',
    has_mask=True
)

sample = dataset[0]
print(sample['image'].shape)  # torch.Size([1, H, W])
print(sample['mask'].shape)   # torch.Size([1, H, W])
```

---

### 5. **trainer.py** - 训练逻辑
**作用**: 实现完整的训练和验证循环

**`train_model()` 函数详解**:

#### 参数:
- `model`: U-Net 模型实例
- `train_loader`: 训练集 DataLoader
- `val_loader`: 验证集 DataLoader
- `device`: 运算设备 (cuda/cpu)
- `args`: 训练参数配置

#### 训练流程:

**1. 初始化阶段**:
```python
- 模型移到 GPU/CPU
- 创建 Adam 优化器
- 定义损失函数: BCEWithLogitsLoss (二元交叉熵)
- 初始化最佳 Dice Score 跟踪器
```

**2. 每个 Epoch 的训练阶段**:
```python
model.train()  # 设置为训练模式
for batch in train_loader:
    1. 加载图像和掩码到设备
    2. 前向传播: logits = model(images)
    3. 计算损失: loss = BCE(logits, masks) + DiceLoss(logits, masks)
    4. 反向传播: loss.backward()
    5. 参数更新: optimizer.step()
    6. 累计训练损失
```

**3. 每个 Epoch 的验证阶段**:
```python
model.eval()  # 设置为评估模式
with torch.no_grad():  # 关闭梯度计算
    for batch in val_loader:
        1. 加载图像和掩码
        2. 前向传播: logits = model(images)
        3. 计算损失和 Dice Score
        4. 累计验证指标
```

**4. 模型保存**:
```python
if val_dice > best_val_dice:
    best_val_dice = val_dice
    torch.save(model.state_dict(), 'session/best_model.pth')
    print(f"✅ New best model saved (Val Dice={best_val_dice:.4f})")
```

#### 损失函数组合:
```python
总损失 = BCE Loss + Dice Loss

BCE Loss: 逐像素二元交叉熵，关注局部准确性
Dice Loss: 基于重叠度，关注全局形状相似性
```

---

### 6. **utils.py** - 工具函数
**作用**: 提供评估指标计算函数

#### 6.1 `dice_loss_from_logits(logits, targets)`
**功能**: 计算 Dice 损失（用于训练）

**数学公式**:
$$
\text{Dice Loss} = 1 - \frac{2 \times |A \cap B| + \epsilon}{|A| + |B| + \epsilon}
$$

**实现细节**:
```python
1. 将 logits 通过 sigmoid 转为概率: probs = sigmoid(logits)
2. 计算交集: intersection = sum(probs * targets)
3. 计算并集: union = sum(probs) + sum(targets)
4. 计算 Dice 系数: dice = (2 * intersection + ε) / (union + ε)
5. 返回损失: 1 - dice
```

**参数**:
- `logits`: 模型原始输出 (B,1,H,W)
- `targets`: 真实标签 (B,1,H,W)
- `eps`: 平滑项，防止除零 (默认 1e-6)

#### 6.2 `dice_score_from_logits(logits, targets)`
**功能**: 计算 Dice 分数（用于评估）

**与 dice_loss 的区别**:
```python
1. 使用硬预测: preds = (sigmoid(logits) > 0.5)  # 二值化
2. 不计算梯度: @torch.no_grad() 装饰器
3. 返回分数而非损失: 范围 [0, 1]，越高越好
```

**Dice Score 解释**:
- **1.0**: 完美分割，预测与真实完全一致
- **0.8-0.9**: 优秀，医学图像分割常见水平
- **0.97**: 本项目达到的水平，非常优秀
- **0.0**: 完全不重叠

---

### 7. **evaluate.py** - 测试评估
**作用**: 在测试集上运行推理并生成可视化结果

#### 核心函数: `run_inference()`

**参数**:
- `model`: 加载了权重的模型
- `data_loader`: 测试集 DataLoader
- `device`: 运算设备
- `df_paths`: 原始图像路径列表
- `out_mask_dir`: 预测掩码保存目录
- `out_overlay_dir`: 叠加图像保存目录
- `threshold`: 二值化阈值（默认 0.5）

**推理流程**:
```python
1. 模型设为评估模式: model.eval()
2. 关闭梯度计算: @torch.no_grad()

for batch in test_loader:
    3. 前向传播: logits = model(images)
    4. 转为概率: probs = sigmoid(logits)
    5. 二值化预测: preds = (probs > 0.5)
    
    for 每张图像:
        6. 保存预测掩码 (0/255 PNG)
        7. 读取原图并生成红色叠加可视化
        8. 保存叠加图像
```

#### 可视化生成:
```python
# 红色掩码叠加
overlay = 0.7 * 原图(灰度转BGR) + 0.3 * 红色掩码
```

**输出文件**:
- `session/pred_masks/{id}_pred_mask.png`: 二值预测掩码
- `session/overlays/{id}_overlay.png`: 原图+掩码叠加

#### 主函数流程:
```python
1. 读取 test.csv
2. 创建测试数据集 (has_mask=False)
3. 加载最佳模型权重
4. 运行推理
5. 保存所有结果
```

**使用方法**:
```bash
python evaluate.py
```

---

## 🚀 使用指南

### 环境要求

```bash
Python >= 3.8
PyTorch >= 2.0
CUDA >= 11.8 (使用GPU时)
OpenCV
pandas
numpy
```

### 安装依赖

```bash
# 使用 conda 环境
conda activate near

# 或安装依赖
pip install torch torchvision opencv-python pandas numpy
```

### 数据准备

确保数据结构如下:
```
data/
├── xrays/          # X光图像 (.png格式)
├── masks/          # 分割掩码 (.png格式，二值图像)
└── CSVs/
    ├── train.csv   # 格式: xrays,masks
    ├── val.csv     # 格式: xrays,masks
    └── test.csv    # 格式: xrays,masks (masks列可为空)
```

**CSV 文件格式**:
```csv
xrays,masks
data/xrays/0.png,data/masks/0.png
data/xrays/1.png,data/masks/1.png
...
```

### 训练模型

```bash
# 基础训练（使用默认参数）
python main.py

# 自定义参数训练
python main.py -epochs 30 -batch_size 32 -lr 0.0005

# 指定输出目录
python main.py -epochs 20 -out_dir my_experiment
```

**训练输出示例**:
```
Using device: cuda
Epoch [1/20] - Train Loss: 1.0077 - Val Loss: 0.9975 - Val Dice: 0.7487
  ✅ New best model saved to session/best_model.pth (Val Dice=0.7487)
Epoch [2/20] - Train Loss: 0.5656 - Val Loss: 0.4826 - Val Dice: 0.8112
  ✅ New best model saved to session/best_model.pth (Val Dice=0.8112)
...
Epoch [20/20] - Train Loss: 0.0947 - Val Loss: 0.1134 - Val Dice: 0.9784
```

### 评估测试集

```bash
# 需要先完成训练，确保 session/best_model.pth 存在
python evaluate.py

# 自定义输出目录
python evaluate.py -out_dir my_experiment
```

**评估输出**:
```
Using device for evaluation: cuda
Loaded weights from session/best_model.pth
✅ Evaluation finished.
Predicted masks saved to: session/pred_masks
Overlay images saved to: session/overlays
```

---

## 📊 数据集详情

### 统计信息
| 数据集 | 图像数量 | 包含标注 |
|--------|---------|---------|
| 训练集 | 81 | ✅ |
| 验证集 | 21 | ✅ |
| 测试集 | 51 | ❌ |
| **总计** | **153** | **102** |

### 图像规格
- **格式**: PNG
- **颜色空间**: 灰度图 (单通道)
- **尺寸**: 变化（模型自适应）
- **值范围**: [0, 255] → 归一化到 [0, 1]

### 标注说明
- **掩码格式**: 二值图像
- **前景 (骨骼)**: 像素值 > 0
- **背景**: 像素值 = 0
- **标注工具**: 手动标注或半自动工具

---

## 🔬 模型架构详解

### U-Net 特点
1. **对称的编码器-解码器结构**
   - 编码器: 逐步下采样提取高级语义特征
   - 解码器: 逐步上采样恢复空间分辨率

2. **跳跃连接 (Skip Connections)**
   - 将编码器的浅层特征直接传递到解码器
   - 保留细节信息，提高边界精度

3. **多尺度特征融合**
   - 每层学习不同尺度的特征
   - 从局部纹理到全局形状

### 本项目配置
```python
UNetLext(
    input_channels=1,      # 灰度输入
    output_channels=1,     # 单类分割
    basic_width=32,        # 初始通道数
    depth=7,               # 7层编码器
    center_depth=2,        # 中心2层卷积
    convolution='regular', # 常规卷积
    activation='relu'      # ReLU激活
)
```

### 参数量
- **总参数**: 约 3100万
- **模型大小**: 817 MB

---

## 📈 训练策略

### 损失函数设计
```python
总损失 = BCEWithLogitsLoss + DiceLoss

原因:
- BCE: 监督每个像素的分类准确性
- Dice: 优化整体区域的重叠度
- 两者结合: 平衡局部和全局优化
```

### 优化器配置
```python
Adam(
    lr=0.001,           # 学习率
    weight_decay=1e-5   # L2正则化
)
```

### 数据加载
```python
DataLoader(
    batch_size=16,      # 批次大小
    shuffle=True,       # 训练集打乱
    num_workers=4,      # 多进程加载
    pin_memory=True     # 固定内存加速GPU传输
)
```

### 训练技巧
1. **早停机制**: 监控验证集 Dice，保存最佳模型
2. **批归一化**: 加速收敛，提高稳定性
3. **数据归一化**: 图像缩放到 [0,1]
4. **GPU加速**: 自动检测并使用CUDA

---

## 🎯 评估指标

### Dice Similarity Coefficient (DSC)

**定义**:
$$
\text{Dice} = \frac{2 \times |A \cap B|}{|A| + |B|}
$$

其中:
- $A$: 预测的前景像素集合
- $B$: 真实的前景像素集合
- $|A \cap B|$: 交集（正确预测的像素数）
- $|A|$: 预测前景像素总数
- $|B|$: 真实前景像素总数

**解释**:
- 范围: [0, 1]
- 1 表示完美分割
- 0 表示完全不重叠
- 医学图像分割中 Dice > 0.8 通常被认为是优秀的

**本项目表现**:
- 验证集最佳 Dice: **0.9789**
- 超过了大多数医学图像分割基准

### 为什么选择 Dice？
1. **处理类别不平衡**: 医学图像中前景通常占比很小
2. **关注重叠区域**: 直接优化分割质量
3. **可微分**: 可以作为损失函数直接优化

---

## 🖼️ 结果可视化

### 输出文件说明

#### 1. 预测掩码 (`session/pred_masks/`)
- **文件名**: `{原图名}_pred_mask.png`
- **内容**: 二值预测结果
- **像素值**: 
  - 255 (白色): 骨骼（前景）
  - 0 (黑色): 背景
- **用途**: 可用于进一步分析或后处理

#### 2. 叠加可视化 (`session/overlays/`)
- **文件名**: `{原图名}_overlay.png`
- **内容**: 原图 + 红色掩码叠加
- **配色方案**:
  - 70% 原图灰度
  - 30% 红色掩码（前景区域）
- **用途**: 直观评估分割效果

### 查看结果
```bash
# 查看预测掩码
ls session/pred_masks/

# 查看叠加图像
ls session/overlays/

# 使用图像查看器
eog session/overlays/100_overlay.png  # Linux
# 或在文件管理器中直接打开
```

---

## 🔧 高级用法

### 自定义数据增强

修改 `dataset.py`:
```python
import torchvision.transforms as T

def get_transforms():
    return lambda sample: {
        'image': T.RandomHorizontalFlip(p=0.5)(sample['image']),
        'mask': T.RandomHorizontalFlip(p=0.5)(sample['mask']),
    }

dataset = KneeSegDataset(..., transform=get_transforms())
```

### 调整模型复杂度

修改 `main.py`:
```python
# 更深的网络
model = UNetLext(
    basic_width=64,   # 增加通道数
    depth=9,          # 增加深度
    ...
)

# 更轻量的网络
model = UNetLext(
    basic_width=16,
    depth=5,
    convolution='depthwise_separable',  # 深度可分离卷积
    ...
)
```

### 学习率调度

在 `trainer.py` 中添加:
```python
from torch.optim.lr_scheduler import ReduceLROnPlateau

scheduler = ReduceLROnPlateau(
    optimizer, 
    mode='max',      # 监控 Dice 最大值
    factor=0.5,      # 衰减因子
    patience=3       # 容忍轮数
)

# 在验证后调用
scheduler.step(val_dice)
```

### 混合精度训练

加速训练并减少显存:
```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for batch in train_loader:
    with autocast():  # 自动混合精度
        logits = model(images)
        loss = criterion(logits, masks)
    
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

---

## 🐛 常见问题

### 1. CUDA Out of Memory
**问题**: GPU显存不足
**解决方案**:
```python
# 减小批次大小
python main.py -batch_size 8

# 或减少 num_workers
DataLoader(..., num_workers=2)
```

### 2. CSV 列名不匹配
**问题**: `KeyError: 'xray_path'`
**解决方案**:
```python
# 确保 CSV 文件列名与代码一致
# 或修改 main.py 中的列名参数
dataset = KneeSegDataset(
    df=df_train,
    img_col='xrays',    # 与CSV列名匹配
    mask_col='masks',
    ...
)
```

### 3. 图像路径错误
**问题**: `FileNotFoundError: Image not found`
**解决方案**:
```python
# 检查 CSV 中的路径是否正确
# 可以使用绝对路径或添加 root_dir
dataset = KneeSegDataset(
    df=df_train,
    root_dir='/absolute/path/to/data/',  # 添加根目录
    ...
)
```

### 4. 多进程加载问题 (Windows)
**问题**: DataLoader 多进程错误
**解决方案**:
```python
# 设置 num_workers=0
DataLoader(..., num_workers=0)
```

### 5. 模型性能不佳
**可能原因**:
- 训练轮数不足 → 增加 epochs
- 学习率不当 → 调整 lr
- 数据质量问题 → 检查标注
- 过拟合 → 添加数据增强

---

## 📚 参考资料

### 论文
1. **U-Net**: O. Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image Segmentation," MICCAI 2015
   - [论文链接](https://arxiv.org/abs/1505.04597)

2. **Dice Loss**: F. Milletari et al., "V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation," 3DV 2016

### 相关技术
- **语义分割**: 像素级分类任务
- **医学图像分析**: 计算机辅助诊断
- **编码器-解码器**: FCN, SegNet, DeepLab 等架构

### PyTorch 文档
- [DataLoader](https://pytorch.org/docs/stable/data.html)
- [BCEWithLogitsLoss](https://pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html)
- [Adam Optimizer](https://pytorch.org/docs/stable/generated/torch.optim.Adam.html)

---

## 🤝 贡献与扩展

### 可能的改进方向
1. **模型架构**:
   - 尝试 Attention U-Net
   - 集成 ResNet/EfficientNet 主干网络
   - 多尺度输出

2. **训练策略**:
   - 使用 Focal Loss 处理难例
   - 在线难例挖掘
   - 类别权重平衡

3. **数据增强**:
   - 随机旋转、缩放
   - 弹性形变
   - 亮度/对比度调整

4. **后处理**:
   - CRF (条件随机场) 平滑
   - 形态学操作
   - 连通域分析

5. **评估指标**:
   - IoU (Intersection over Union)
   - Hausdorff Distance
   - 边界准确率

---

## 📝 版本历史

### v1.0 (当前)
- ✅ 基础 U-Net 实现
- ✅ BCE + Dice 复合损失
- ✅ 完整训练/验证/测试流程
- ✅ 可视化结果生成
- ✅ 达到 97.89% Dice Score

---

## 📧 联系方式

如有问题或建议，欢迎联系：
- **项目仓库**: [GitHub链接]
- **问题反馈**: [Issues页面]

---

## 📄 许可证

本项目仅用于学术研究和教育目的。

---

**最后更新**: 2025年11月11日
