<h1 align="center">ResNet-Me</h1>

<p align="center">面向 CIFAR-10 的 PyTorch ResNet-18 训练与评估示例。</p>

<p align="center">
  <a href="#环境要求"><img src="https://img.shields.io/badge/Python-3-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python 3"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch"></a>
  <a href="https://www.cs.toronto.edu/~kriz/cifar.html"><img src="https://img.shields.io/badge/Dataset-CIFAR--10-00599C?style=flat-square" alt="CIFAR-10 数据集"></a>
</p>

<p align="center">
  <a href="#快速开始">快速开始</a> · <a href="#命令行参数">命令行参数</a> · <a href="#项目结构">项目结构</a> · <a href="#许可证">许可证</a>
</p>

## 项目简介

ResNet-Me 使用 PyTorch 实现面向 32×32 彩色图像的 ResNet-18，并提供 CIFAR-10 数据加载、训练、验证和模型保存流程。模型、数据、训练和评估逻辑分别放在独立文件中，适合阅读残差网络实现或作为改造起点。

当前命令行入口固定使用 ResNet-18，不提供 ResNet-34、ResNet-50 等变体选择。

## 核心功能

| 能力 | 说明 |
|---|---|
| ResNet-18 模型 | 使用 `BasicBlock` 构建四个残差阶段，默认输出 10 类分类结果 |
| CIFAR-10 数据加载 | 读取官方 Python 批次文件，训练集包含翻转、裁剪和颜色扰动 |
| 训练与评估 | 使用 Adam 和交叉熵训练，报告准确率与加权 F1，并保存验证准确率最高的模型 |
| 设备选择 | 检测到 CUDA 时使用 GPU，否则自动使用 CPU |

## 快速开始

### 环境要求

| 项目 | 要求 |
|---|---|
| Python | Python 3 环境；仓库未声明具体最低版本 |
| Python 依赖 | `torch`、`torchvision`、`numpy`、`scikit-learn`、`tqdm` |
| 数据 | CIFAR-10 Python 批次文件 |
| GPU | 可选；无 CUDA 时使用 CPU |

### 安装

```bash
git clone https://github.com/foorgange/resnet-me.git
cd resnet-me
python -m pip install torch torchvision numpy scikit-learn tqdm
```

仓库未提供 `requirements.txt`，以上命令按源码中的实际依赖列出。PyTorch 的 CPU/CUDA 安装包可按需参照[官方安装说明](https://pytorch.org/get-started/locally/)选择。

### 准备数据

从 [CIFAR-10 官方页面](https://www.cs.toronto.edu/~kriz/cifar.html)下载 Python 版本并解压。`--data_dir` 应指向包含 `cifar-10-batches-py` 的目录，默认结构如下。

```text
datas/cifar-10-python/
└── cifar-10-batches-py/
    ├── data_batch_1
    ├── data_batch_2
    ├── data_batch_3
    ├── data_batch_4
    ├── data_batch_5
    └── test_batch
```

数据加载器读取 `data_batch_1` 至 `data_batch_5` 作为训练集，读取 `test_batch` 作为验证集与评估集。

### 训练

```bash
python main.py --data_dir ./datas/cifar-10-python --epochs 20 --batch_size 64 --lr 0.001
```

训练过程会打印所用设备、每轮训练损失与准确率、验证准确率和 F1。当验证准确率超过此前最佳值时，模型会保存到 `best_model.pth`。

### 评估

先完成训练或提供可用的模型文件，再运行：

```bash
python main.py --mode eval --data_dir ./datas/cifar-10-python --model_path best_model.pth
```

命令会加载模型权重，并在测试集上输出 `Evaluation Accuracy` 与 `F1-score`。

## 命令行参数

`main.py` 当前支持以下参数：

| 参数 | 说明 | 默认值 |
|---|---|---|
| `--mode` | 运行模式：`train` 或 `eval` | `train` |
| `--data_dir` | 包含 `cifar-10-batches-py` 的目录 | `./datas/cifar-10-python` |
| `--model_path` | 模型保存或加载路径 | `best_model.pth` |
| `--epochs` | 训练轮数 | `20` |
| `--batch_size` | 数据加载批量 | `64` |
| `--lr` | Adam 学习率 | `0.001` |

仓库没有 `config.py`；训练配置通过 `main.py` 的命令行参数传入。

## 项目结构

```text
resnet-me/
├── main.py          # 命令行入口，选择训练或评估
├── model.py         # BasicBlock、ResNet 与 ResNet18
├── data_loader.py   # CIFAR-10 数据集与 DataLoader
├── train.py         # 训练循环与最佳模型保存
├── evaluate.py      # 准确率与加权 F1 计算
├── utils.py         # 模型保存与加载
└── README.md
```

## 许可证

仓库当前未包含 `LICENSE` 文件，也未在包元数据中声明许可证。再分发或二次使用前，请先确认授权。
