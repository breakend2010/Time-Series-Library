# Time-Series-Library (TSlib) 代码百科

## 项目概述

Time-Series-Library (TSlib) 是由清华大学开发的一个开源深度学习时序分析库，专门为深度时序分析研究人员设计。该库提供了简洁的代码框架来评估先进的深度时序模型或开发新模型，涵盖了五个主流时序分析任务：长期预测、短期预测、缺失值填补、异常检测和分类。

### 主要特性

- **统一的模型框架**：集成17种先进的时序分析深度学习模型
- **多任务支持**：长期预测、短期预测、缺失值填补、异常检测、分类
- **模块化设计**：清晰的数据处理、模型构建、训练评估流程
- **丰富的预训练脚本**：提供完整的实验脚本用于复现论文结果

---

## 项目架构

### 目录结构

```
/workspace/
├── data_provider/          # 数据加载与预处理模块
│   ├── data_factory.py    # 数据工厂（根据任务类型返回对应数据集）
│   ├── data_loader.py     # 各类数据集加载器实现
│   ├── m4.py             # M4竞赛数据集处理
│   └── uea.py            # UEA时序分类数据集处理
│
├── exp/                   # 实验执行模块
│   ├── exp_basic.py      # 实验基类，定义模型构建、设备管理等基础功能
│   ├── exp_long_term_forecasting.py    # 长期预测实验
│   ├── exp_short_term_forecasting.py    # 短期预测实验
│   ├── exp_imputation.py # 缺失值填补实验
│   ├── exp_anomaly_detection.py         # 异常检测实验
│   └── exp_classification.py            # 分类实验
│
├── layers/               # 神经网络层组件
│   ├── AutoCorrelation.py         # 自相关注意力机制
│   ├── Autoformer_EncDec.py       # Autoformer编码器-解码器
│   ├── Conv_Blocks.py             # 卷积块
│   ├── Crossformer_EncDec.py      # Crossformer编码器-解码器
│   ├── Embed.py                   # 时间特征嵌入
│   ├── FourierCorrelation.py       # 傅里叶相关注意力
│   ├── MultiWaveletCorrelation.py  # 多小波相关
│   ├── Pyraformer_EncDec.py       # Pyraformer编码器-解码器
│   ├── SelfAttention_Family.py    # 自注意力家族
│   └── Transformer_EncDec.py       # Transformer编码器-解码器
│
├── models/               # 时序分析模型实现
│   ├── Autoformer.py     # Autoformer模型
│   ├── Transformer.py    # 标准Transformer模型
│   ├── TimesNet.py       # TimesNet模型
│   ├── Informer.py       # Informer模型
│   ├── FEDformer.py      # FEDformer模型
│   ├── PatchTST.py       # PatchTST模型
│   ├── iTransformer.py   # iTransformer模型
│   ├── DLinear.py        # DLinear模型
│   ├── LightTS.py        # LightTS模型
│   ├── ETSformer.py      # ETSformer模型
│   ├── Pyraformer.py     # Pyraformer模型
│   ├── MICN.py           # MICN模型
│   ├── Crossformer.py    # Crossformer模型
│   ├── FiLM.py           # FiLM模型
│   ├── Reformer.py       # Reformer模型
│   ├── Nonstationary_Transformer.py  # 非平稳Transformer
│   └── Koopa.py          # Koopa模型
│
├── utils/               # 工具函数
│   ├── losses.py         # 损失函数定义
│   ├── metrics.py        # 评估指标计算
│   ├── masking.py        # 掩码处理工具
│   ├── timefeatures.py   # 时间特征提取
│   ├── tools.py          # 通用工具（早停、可视化等）
│   └── m4_summary.py     # M4竞赛评估工具
│
├── scripts/             # 实验脚本
│   ├── long_term_forecast/    # 长期预测脚本
│   ├── short_term_forecast/  # 短期预测脚本
│   ├── imputation/           # 缺失值填补脚本
│   ├── anomaly_detection/     # 异常检测脚本
│   └── classification/        # 分类脚本
│
├── tutorial/            # 教程与示例
│   └── TimesNet_tutorial.ipynb  # TimesNet详细教程
│
├── run.py               # 主入口文件
└── requirements.txt     # 依赖包列表
```

---

## 核心模块详解

### 1. 数据加载模块 (data_provider)

#### data_factory.py

数据工厂模块，负责根据配置参数创建对应的数据集和数据加载器。

**主要函数**

```python
def data_provider(args, flag):
    """
    根据任务类型和数据配置返回对应的数据集和数据加载器
    
    参数:
        args: 包含所有配置的参数对象
        flag: 数据集类型 ('train', 'val', 'test')
    
    返回:
        dataset: 数据集实例
        dataloader: PyTorch数据加载器
    """
```

**支持的数掘集类型**

- `Dataset_ETT_hour`: ETT数据集（小时级别）
- `Dataset_ETT_minute`: ETT数据集（分钟级别）
- `Dataset_Custom`: 自定义CSV格式数据集
- `Dataset_M4`: M4竞赛数据集
- `PSMSegLoader`, `MSLSegLoader`, `SMAPSegLoader`, `SMDSegLoader`, `SWATSegLoader`: 异常检测数据集
- `UEAloader`: UEA时序分类数据集

#### data_loader.py

各类数据集的具体实现，包含以下主要类：

**Dataset_ETT_hour / Dataset_ETT_minute**

```python
class Dataset_ETT_hour(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h'):
        """
        初始化ETT小时级数据集
        
        参数:
            root_path: 数据根目录
            flag: 数据集划分类型 ('train', 'val', 'test')
            size: [seq_len, label_len, pred_len] 三元组
            features: 预测任务类型
                - 'M': 多变量输入预测多变量输出
                - 'S': 单变量输入预测单变量输出
                - 'MS': 多变量输入预测单变量输出
            target: 目标特征列名
            scale: 是否进行标准化
            timeenc: 时间编码方式 (0=手工特征, 1=傅里叶特征)
            freq: 时间频率 ('h': 小时, 't': 分钟, 'd': 天等)
        """
```

**Dataset_Custom**

用于加载自定义CSV格式数据集，自动按7:2:1比例划分训练/验证/测试集。

**Dataset_M4**

处理M4时间序列竞赛数据，支持Yearly、Quarterly、Monthly等不同频率的数据。

#### m4.py

M4竞赛数据集的专用加载器，包含M4元数据和标准化处理逻辑。

#### uea.py

UEA时间序列分类档案的数据加载器，支持变长时间序列和缺失值插值处理。

---

### 2. 实验执行模块 (exp)

#### exp_basic.py - 实验基类

所有实验类的基类，负责模型构建和设备管理。

**核心类 Exp_Basic**

```python
class Exp_Basic(object):
    def __init__(self, args):
        """
        初始化实验基类
        
        主要功能:
            1. 加载模型字典，注册所有可用模型
            2. 获取计算设备 (CPU/GPU)
            3. 构建模型实例
        """
        self.args = args
        self.model_dict = {
            'TimesNet': TimesNet,
            'Autoformer': Autoformer,
            'Transformer': Transformer,
            'Nonstationary_Transformer': Nonstationary_Transformer,
            'DLinear': DLinear,
            'FEDformer': FEDformer,
            'Informer': Informer,
            'LightTS': LightTS,
            'Reformer': Reformer,
            'ETSformer': ETSformer,
            'PatchTST': PatchTST,
            'Pyraformer': Pyraformer,
            'MICN': MICN,
            'Crossformer': Crossformer,
            'FiLM': FiLM,
            'iTransformer': iTransformer,
            'Koopa': Koopa,
        }
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)
    
    def _build_model(self):
        """子类必须实现的模型构建方法"""
        raise NotImplementedError
    
    def _acquire_device(self):
        """根据配置获取计算设备"""
        # 自动检测CUDA可用性，支持单GPU和多GPU并行
```

**支持的模型列表**

| 模型名称 | 论文发表 | 主要特点 |
|---------|---------|---------|
| TimesNet | ICLR 2023 | 时序2D变化建模，当前综合性能最佳 |
| iTransformer | arXiv 2023 | 逆Transformer，长期预测SOTA |
| PatchTST | ICLR 2023 | 64词Token化策略 |
| DLinear | AAAI 2023 | 简化线性基线 |
| FEDformer | ICML 2022 | 频域增强分解 |
| Autoformer | NeurIPS 2021 | 自相关机制+季节趋势分解 |
| Informer | AAAI 2021 | ProbSparse注意力+蒸馏 |
| ETSformer | arXiv 2022 | 指数平滑Transformer |
| Non-stationary Transformer | NeurIPS 2022 | 去平稳性处理 |
| Pyraformer | ICLR 2022 | 金字塔式注意力 |
| LightTS | arXiv 2022 | 轻量采样MLP结构 |
| MICN | ICLR 2023 | 多尺度局部全局建模 |
| Crossformer | ICLR 2023 | 跨维度依赖建模 |
| FiLM | NeurIPS 2022 | 频率增强勒让德记忆 |
| Reformer | ICLR 2020 | 可逆层+局部敏感哈希 |
| Koopa | NeurIPS 2023 | Koopman预测器 |

#### exp_long_term_forecasting.py - 长期预测实验

继承自Exp_Basic，实现长期时序预测任务的完整训练和测试流程。

**核心类 Exp_Long_Term_Forecast**

```python
class Exp_Long_Term_Forecast(Exp_Basic):
    def _build_model(self):
        """构建选定的预测模型"""
        model = self.model_dict[self.args.model].Model(self.args).float()
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model
    
    def _get_data(self, flag):
        """获取指定类型的数据加载器"""
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader
    
    def _select_optimizer(self):
        """选择优化器（默认Adam）"""
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim
    
    def _select_criterion(self):
        """选择损失函数（默认MSE）"""
        criterion = nn.MSELoss()
        return criterion
    
    def train(self, setting):
        """
        完整的训练流程
        
        步骤:
            1. 加载训练/验证/测试数据
            2. 创建早停检查点保存目录
            3. 迭代训练多个epoch
            4. 每个epoch进行训练、验证、测试
            5. 使用早停策略防止过拟合
            6. 加载最佳模型权重
        """
    
    def vali(self, vali_data, vali_loader, criterion):
        """在验证集上评估模型性能"""
    
    def test(self, setting, test=0):
        """在测试集上评估模型，保存预测结果和指标"""
```

**长期预测训练流程**

```
┌─────────────────────────────────────────────────────────────┐
│                    长期预测训练流程                           │
├─────────────────────────────────────────────────────────────┤
│  1. 数据准备                                                 │
│     └── 加载 train/val/test 数据集                           │
│                                                             │
│  2. 模型初始化                                               │
│     └── 根据 args.model 创建对应的模型实例                     │
│     └── 配置优化器 (Adam) 和损失函数 (MSE)                    │
│                                                             │
│  3. 训练循环 (for epoch in range(train_epochs))             │
│     ┌──────────────────────────────────────────────────┐    │
│     │  for batch in train_loader:                       │    │
│     │      前向传播 → 计算损失 → 反向传播 → 更新参数        │    │
│     └──────────────────────────────────────────────────┘    │
│     │  验证集评估 → 早停检查                                 │
│     │  测试集评估                                           │
│                                                             │
│  4. 模型保存                                                 │
│     └── 保存最佳验证损失对应的模型权重                         │
│                                                             │
│  5. 测试推理                                                 │
│     └── 加载最佳模型 → 测试集预测 → 保存结果                   │
└─────────────────────────────────────────────────────────────┘
```

#### exp_short_term_forecasting.py - 短期预测实验

处理M4竞赛等短期预测任务。

#### exp_imputation.py - 缺失值填补实验

处理时序数据中随机缺失值的填补任务。

#### exp_anomaly_detection.py - 异常检测实验

基于重构误差检测时序异常点。

#### exp_classification.py - 分类实验

对时序数据进行分类任务（如UEA数据集）。

---

### 3. 模型层组件 (layers)

#### AutoCorrelation.py

自相关注意力机制（Autoformer的核心组件）：

```python
class AutoCorrelation(nn.Module):
    def __init__(self, mask_flag=True, factor=1, scale=None, attention_dropout=0.1, output_attention=False):
        """
        自相关注意力机制
        
        参数:
            mask_flag: 是否使用掩码
            factor: 采样因子（控制计算复杂度）
            scale: 注意力分数缩放因子
            attention_dropout: Dropout比例
            output_attention: 是否输出注意力权重
        """
```

#### Embed.py

时间序列特征嵌入模块：

```python
class PositionalEmbedding(nn.Module):
    """位置编码嵌入"""

class TokenEmbedding(nn.Module):
    """Token嵌入"""

class FixedEmbedding(nn.Module):
    """固定位置编码（不可学习）"""

class TimeFeatureEmbedding(nn.Module):
    """时间特征嵌入（年/月/日/时/分等）"""

class DataEmbedding(nn.Module):
    """
    综合数据嵌入
    组合值嵌入 + 时间特征嵌入 + 可选的位置编码
    """
```

#### SelfAttention_Family.py

自注意力机制家族实现：

- `FullAttention`: 标准全注意力
- `ProbAttention`: ProbSparse注意力（Informer使用）
- `CrossAttention`: 交叉注意力（解码器使用）

#### Transformer_EncDec.py / Autoformer_EncDec.py

编码器-解码器架构实现：

```python
class EncoderLayer(nn.Module):
    """标准Transformer编码器层"""
    # Self-Attention + Feed Forward + LayerNorm

class DecoderLayer(nn.Module):
    """标准Transformer解码器层"""
    # Self-Attention + Cross-Attention + Feed Forward

class AutoformerEncoder(nn.Module):
    """Autoformer专用编码器，包含季节性分解"""

class AutoformerDecoder(nn.Module):
    """Autoformer专用解码器，包含趋势分解"""
```

---

### 4. 模型实现 (models)

所有模型都遵循统一的接口设计：

```python
class Model(nn.Module):
    def __init__(self, args):
        """初始化模型，接收配置参数"""
        super().__init__()
        self.args = args
        # 模型特定初始化
    
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        """
        前向传播
        
        参数:
            x_enc: 编码器输入 (batch, seq_len, features)
            x_mark_enc: 编码器时间标记
            x_dec: 解码器输入
            x_mark_dec: 解码器时间标记
        
        返回:
            模型预测输出
        """
```

#### TimesNet.py

当前综合性能最佳的模型，通过将时序转换为一维信号进行2D变化建模：

```python
class TimesNet(nn.Module):
    def __init__(self, args):
        # 参数
        self.seq_len = args.seq_len
        self.label_len = args.label_len
        self.pred_len = args.pred_len
        self.model = nn.ModuleList([
            TimesBlock(args) for _ in range(args.e_layers)
        ])
    
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # TimesBlock: 时序 → 2D变换 → 傅里叶分析 → 逆2D变换
```

**核心创新**：将时序的时域变化通过2D空间表征，利用2D卷积捕获多尺度时间模式。

#### Autoformer.py

具有自相关机制的分解Transformer：

```python
class Autoformer(nn.Module):
    def __init__(self, args):
        # 编码器: 季节性分解 + 自相关
        # 解码器: 趋势预测 + 季节性自相关
        self.enc_embedding = DataEmbedding_wo_pos(args.enc_in, args.d_model, ...)
        self.dec_embedding = DataEmbedding_wo_pos(args.dec_in, args.d_model, ...)
        self.encoder = Encoder(...)
        self.decoder = Decoder(...)
```

**核心创新**：
- 季节性趋势分解（Series Decomposition Block）
- 自相关机制替代标准注意力

#### Informer.py

针对长序列时序预测的高效Transformer：

```python
class Informer(nn.Module):
    def __init__(self, args):
        # ProbSparse自注意力
        # 知识蒸馏
        # 生成式解码
```

**核心创新**：
- ProbSparse注意力（O(LlogL)复杂度）
- 知识蒸馏压缩特征图
- 生成式风格解码

#### FEDformer.py

频域增强的分解Transformer：

```python
class FEDformer(nn.Module):
    def __init__(self, args):
        # 傅里叶/小波变换替代自注意力
        # 频率域的季节性趋势分解
```

**核心创新**：
- Frequency Enhanced Block
- 频域与时域的双向变换

#### iTransformer.py

逆Transformer架构，当前长期预测SOTA：

```python
class iTransformer(nn.Module):
    def __init__(self, args):
        # 将变量维度作为序列处理
        # 独立的变量级自注意力
```

**核心创新**：将时序的变量维度视为"序列"，而非时间维度，这是概念上的根本性转变。

#### PatchTST.py

基于Patch的Transformer：

```python
class PatchTST(nn.Module):
    def __init__(self, args):
        # Patch化处理（将连续时间步打包为Token）
        # Channel独立性
        # 可逆归一化
```

**核心创新**：
- 将时间序列划分为固定长度的Patch
- 通道独立处理，避免维度间干扰

#### DLinear.py

简化线性基线模型：

```python
class DLinear(nn.Module):
    def __init__(self, args):
        # 季节性分解
        # 简单的线性映射
        self.decomposition = series_decomp(args.moving_avg)
        self.linear_S = nn.Linear(seq_len, pred_len)
        self.linear_T = nn.Linear(seq_len, pred_len)
```

**核心创新**：极简架构，证明Transformer在简单基线面前不一定有效。

#### Transformer.py

标准Transformer实现：

```python
class Transformer(nn.Module):
    def __init__(self, args):
        self.enc_embedding = DataEmbedding(args.enc_in, args.d_model, ...)
        self.dec_embedding = DataEmbedding(args.dec_in, args.d_model, ...)
        self.encoder = Encoder(...)
        self.decoder = Decoder(...)
```

---

### 5. 工具函数 (utils)

#### metrics.py

评估指标计算：

```python
def metric(preds, trues):
    """
    计算预测评估指标
    
    参数:
        preds: 预测值 (N, pred_len, features)
        trues: 真实值
    
    返回:
        mae: 平均绝对误差
        mse: 均方误差
        rmse: 均方根误差
        mape: 平均绝对百分比误差
        mspe: 均方百分比误差
    """
```

#### tools.py

常用工具函数：

```python
class EarlyStopping:
    """早停策略，当验证损失连续N个epoch不下降时停止训练"""
    def __init__(self, patience=7, verbose=False, delta=0):
        
    def __call__(self, val_loss, model, path):
        """检查是否应该早停"""

def adjust_learning_rate(optimizer, epoch, args):
    """根据配置调整学习率"""

def visual(true, preds, save_path):
    """可视化预测结果"""
```

#### masking.py

掩码处理工具，用于处理缺失值填补任务中的mask标记。

#### timefeatures.py

时间特征提取：

```python
def time_features(dates, freq='h'):
    """
    从日期时间中提取时间特征
    
    支持频率:
        's': 秒级
        't': 分钟级
        'h': 小时级
        'd': 天级
        'b': 工作日
        'w': 周级
        'm': 月级
    
    返回:
        时间特征向量
    """
```

---

## 依赖关系

### 核心依赖

```
torch==1.7.1              # PyTorch深度学习框架
numpy==1.23.5             # 数值计算
pandas==1.5.3             # 数据处理
scikit-learn==1.2.2       # 机器学习工具
scipy==1.10.1             # 科学计算
```

### 专用依赖

```
einops==0.4.0             # 张量重塑（TimesNet等模型使用）
reformer-pytorch==1.4.4   # Reformer模型实现
sktime==0.16.1            # 时序分析工具包
patool==1.12              # 压缩文件处理
sympy==1.11.1             # 符号数学
matplotlib==3.7.0         # 可视化
tqdm==4.64.1              # 进度条
```

### 依赖关系图

```
                    ┌─────────────┐
                    │  PyTorch   │
                    │  (核心框架) │
                    └──────┬──────┘
                           │
         ┌─────────────────┼─────────────────┐
         │                 │                 │
         ▼                 ▼                 ▼
    ┌─────────┐      ┌──────────┐      ┌─────────┐
    │NumPy/   │      │神经网络层│      │数据加载 │
    │Pandas   │      │(layers/) │      │(DataLoader)│
    └────┬────┘      └────┬─────┘      └────┬────┘
         │                │                 │
         └────────────────┼─────────────────┘
                          ▼
                    ┌─────────────┐
                    │   Models    │
                    │(models/*.py)│
                    └──────┬──────┘
                          │
                          ▼
                    ┌─────────────┐
                    │   Exp模块   │
                    │ (exp/*.py)  │
                    └──────┬──────┘
                          │
                          ▼
                    ┌─────────────┐
                    │   Metrics   │
                    │(utils/metrics)│
                    └─────────────┘
```

---

## 项目运行方式

### 1. 环境配置

```bash
# 安装依赖
pip install -r requirements.txt

# 准备数据
# 从Google Drive/Tsinghua Cloud/Baidu Drive下载预处理数据集
# 放置在 ./dataset/ 目录下
```

### 2. 数据集结构

```
./dataset/
├── ETT/                      # ETT电力变压器数据集
│   ├── ETTh1.csv
│   ├── ETTh2.csv
│   ├── ETTm1.csv
│   └── ETTm2.csv
├── ECL/                      # 电力消耗数据集
├── Traffic/                  # 交通流量数据集
├── Weather/                  # 天气数据集
├── Exchange/                 # 汇率数据集
├── ILI/                      # 流感样疾病数据集
├── anomaly/                  # 异常检测数据集
│   ├── MSL/
│   ├── PSM/
│   ├── SMAP/
│   ├── SMD/
│   └── SWAT/
├── classification/           # 分类数据集 (UEA格式)
└── m4/                       # M4竞赛数据集
```

### 3. 运行实验

#### 方式一：使用run.py主入口

```bash
# 长期预测
python run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --model_id test \
    --model TimesNet \
    --data ETTh1 \
    --root_path ./data/ETT/ \
    --data_path ETTh1.csv \
    --features M \
    --seq_len 96 \
    --label_len 48 \
    --pred_len 96 \
    --e_layers 2 \
    --d_layers 1 \
    --factor 1 \
    --enc_in 7 \
    --dec_in 7 \
    --c_out 7 \
    --d_model 512 \
    --n_heads 8 \
    --d_ff 2048 \
    --moving_avg 25 \
    --dropout 0.1 \
    --train_epochs 10 \
    --batch_size 32 \
    --patience 3 \
    --learning_rate 0.0001 \
    --use_gpu

# 短期预测
python run.py \
    --task_name short_term_forecast \
    --model TimesNet \
    --data M4 \
    --seasonal_patterns Monthly

# 缺失值填补
python run.py \
    --task_name imputation \
    --model TimesNet \
    --data ETTh1 \
    --mask_rate 0.25

# 异常检测
python run.py \
    --task_name anomaly_detection \
    --model TimesNet \
    --data PSM \
    --anomaly_ratio 0.25

# 分类
python run.py \
    --task_name classification \
    --model TimesNet \
    --data UEA
```

#### 方式二：使用Shell脚本

```bash
# 长期预测
bash ./scripts/long_term_forecast/ETT_script/TimesNet_ETTh1.sh

# 短期预测
bash ./scripts/short_term_forecast/TimesNet_M4.sh

# 缺失值填补
bash ./scripts/imputation/ETT_script/TimesNet_ETTh1.sh

# 异常检测
bash ./scripts/anomaly_detection/PSM/TimesNet.sh

# 分类
bash ./scripts/classification/TimesNet.sh
```

### 4. 主要命令行参数

#### 基本配置
| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--task_name` | str | required | 任务类型 |
| `--is_training` | int | 1 | 训练(1)或仅测试(0) |
| `--model_id` | str | test | 实验标识符 |
| `--model` | str | Autoformer | 模型名称 |

#### 数据配置
| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--data` | str | ETTm1 | 数据集类型 |
| `--root_path` | str | ./data/ETT/ | 数据根目录 |
| `--data_path` | str | ETTh1.csv | 数据文件名 |
| `--features` | str | M | 预测特征类型 |
| `--target` | str | OT | 目标特征 |
| `--freq` | str | h | 时间频率 |

#### 预测任务参数
| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--seq_len` | int | 96 | 输入序列长度 |
| `--label_len` | int | 48 | 起始令牌长度 |
| `--pred_len` | int | 96 | 预测序列长度 |

#### 模型参数
| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--d_model` | int | 512 | 模型维度 |
| `--n_heads` | int | 8 | 注意力头数 |
| `--e_layers` | int | 2 | 编码器层数 |
| `--d_layers` | int | 1 | 解码器层数 |
| `--d_ff` | int | 2048 | 前馈网络维度 |
| `--dropout` | int | 0.1 | Dropout比例 |

#### 训练参数
| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--train_epochs` | int | 10 | 训练轮数 |
| `--batch_size` | int | 32 | 批大小 |
| `--patience` | int | 3 | 早停耐心值 |
| `--learning_rate` | float | 0.0001 | 学习率 |

---

## 扩展开发指南

### 添加新模型

1. **创建模型文件**：在 `models/` 目录下创建新模型文件

```python
# models/MyModel.py
import torch
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        # 模型组件初始化
        
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # 前向传播逻辑
        return output
```

2. **注册模型**：在 `exp/exp_basic.py` 的 `model_dict` 中添加

```python
from models import MyModel

class Exp_Basic(object):
    def __init__(self, args):
        self.model_dict = {
            # ... 其他模型 ...
            'MyModel': MyModel,
        }
```

3. **创建脚本**：在 `scripts/` 目录下创建对应的Shell脚本

```bash
# scripts/long_term_forecast/ETT_script/MyModel_ETTh1.sh
# 参考现有脚本编写
```

### 添加新数据集

1. **创建数据集类**：在 `data_provider/data_loader.py` 中添加

```python
class Dataset_MyDataset(Dataset):
    def __init__(self, root_path, flag='train', size=None, ...):
        # 初始化数据加载逻辑
        
    def __read_data__(self):
        # 数据读取和预处理
        
    def __getitem__(self, index):
        # 返回单个样本
        return seq_x, seq_y, seq_x_mark, seq_y_mark
    
    def __len__(self):
        return 数据集样本数
```

2. **注册数据集**：在 `data_provider/data_factory.py` 中添加分支

---

## 任务说明

### 1. 长期预测 (Long-term Forecasting)

预测未来多个时间步的值，支持96-720步预测长度。

**典型应用场景**：
- 电力负荷预测
- 交通流量预测
- 股票价格预测

**评估指标**：MSE、MAE

### 2. 短期预测 (Short-term Forecasting)

基于历史数据预测未来短期值（M4竞赛格式）。

**典型应用场景**：
- 销售预测
- 需求预测
- 库存管理

**评估指标**：MASE、SMAPE、OWA

### 3. 缺失值填补 (Imputation)

填补时序数据中的随机缺失值。

**典型应用场景**：
- 传感器数据修复
- 医疗记录补全
- 金融数据清洗

**评估指标**：MSE、MAE

### 4. 异常检测 (Anomaly Detection)

识别时序数据中的异常点或异常段。

**典型应用场景**：
- 系统监控
- 故障检测
- 网络安全

**评估指标**：precision、recall、F1-score

### 5. 分类 (Classification)

对时序数据进行分类判断。

**典型应用场景**：
- 医疗诊断
- 活动识别
- 语音识别

**评估指标**：Accuracy、F1-score

---

## 模型性能排行榜

| 任务 | 🥇 第一名 | 🥈 第二名 | 🥉 第三名 |
|------|----------|----------|----------|
| 长期预测 | iTransformer | PatchTST | TimesNet |
| 短期预测 | TimesNet | Non-stationary Transformer | FEDformer |
| 缺失值填补 | TimesNet | Non-stationary Transformer | Autoformer |
| 异常检测 | TimesNet | Non-stationary Transformer | Informer |
| 分类 | TimesNet | FEDformer | Autoformer |

---

## 最佳实践建议

### 1. 数据预处理
- 使用 `StandardScaler` 进行标准化
- 合理设置 `seq_len`、`label_len`、`pred_len`
- 选择合适的 `timeenc` 编码方式

### 2. 模型选择
- **长期预测**：优先尝试 iTransformer 或 PatchTST
- **异常检测**：推荐使用 TimesNet
- **快速基线**：DLinear 可作为简单但有效的基线

### 3. 训练技巧
- 使用早停策略防止过拟合
- 适当调整 `learning_rate`（建议范围 1e-5 ~ 1e-3）
- 多GPU训练时注意 `batch_size` 的调整

### 4. 调参建议
| 参数 | 小数据集 | 大数据集 |
|------|---------|---------|
| `d_model` | 128-256 | 512-1024 |
| `e_layers` | 1-2 | 2-4 |
| `batch_size` | 16-32 | 32-64 |
| `learning_rate` | 1e-4 ~ 1e-3 | 1e-5 ~ 1e-4 |

---

## 常见问题

### Q1: 如何处理GPU内存不足？
```bash
# 减小batch_size
--batch_size 16

# 使用自动混合精度
--use_amp
```

### Q2: 如何复现论文结果？
参考 `scripts/` 目录下的官方脚本，使用相同的参数配置。

### Q3: 如何添加自定义数据集？
参考 `Dataset_Custom` 类的实现，确保CSV文件第一列为日期列。

### Q4: 训练中断后如何继续？
设置 `--is_training 0` 进行仅测试模式，加载已有checkpoint进行评估。

---

## 参考资源

- **官方仓库**: https://github.com/thuml/Time-Series-Library
- **TimesNet论文**: https://arxiv.org/abs/2210.02186
- **iTransformer论文**: https://arxiv.org/abs/2310.06625
- **详细教程**: `tutorial/TimesNet_tutorial.ipynb`

---

*本文档由Code Wiki自动生成，基于Time-Series-Library项目最新代码版本。*
