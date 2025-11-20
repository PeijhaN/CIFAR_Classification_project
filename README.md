# CIFAR10 / CIFAR100 图像分类课程实验项目说明
'''
**姓名：裴纪涵**  
**学号：25210180044**  
**课程：深度生成模型导论**  
**日期：2025 年 10 月**  
**实验平台：Cloud Studio（GPU：T4 16GB，CPU：8核，RAM：32GB）**  
**框架：PyTorch + CUDA 11.8**
'''
---

## 一、项目简介

本实验通过 CIFAR-10 与 CIFAR-100 两个经典图像分类数据集，  
比较多种神经网络结构在训练速度、准确率、泛化能力和过拟合控制方面的性能差异。  

项目主要内容包括：  
- 不同模型（SimpleCNN、VGG11、ResNet18、ViT-Tiny）的搭建与训练；  
- 数据预处理与数据增强策略（Aug / AdvAug）的应用；  
- 训练过程可视化与早停机制实现；  
- 多模型性能汇总与对比分析。  

---

## 二、环境配置

### 软件环境
| 项目 | 版本 |
|------|------|
| Python | 3.10 |
| PyTorch | 2.3.0 |
| CUDA | 11.8 |
| cuDNN | 8.9 |
| NumPy | ≥1.23 |
| Matplotlib | ≥3.8 |
| OpenCV | ≥4.9 |
| TensorBoard | ≥2.15 |

### Conda 环境创建
```bash
conda create -n cifar python=3.10
conda activate cifar
pip install torch torchvision torchaudio --index-url https://pypi.tuna.tsinghua.edu.cn/simple
pip install numpy matplotlib opencv-python tqdm tensorboard pandas
```

---

## 三、项目结构

结果文件runs 和 runs_summary 文件夹没有在作业文件中提交， 仅提交了code 和 README.md文件

```
CIFAR_Project/
│
|── README.md                     # 本说明文件
│
├── code/                         # 主代码目录
│   ├── train.py                  # 主训练脚本，记录训练日志并实现模型训练与早停
│   ├── dataset.py                # 数据加载与增强
│   ├── models.py                 # 模型定义（SimpleCNN / VGG11 / ResNet18 / ViT-Tiny）
│   ├── utils.py                  # 工具函数（训练与评估函数封装）
│   ├── multi_train_parallel.py   # GPUP并行训练运行全部实验并生成汇总表
│   ├── plot_logs_traning_curves.py # 绘制训练过程曲线
│   ├── plot_val_accuracy_compare.py # 模型验证准确率对比图
│   ├── plot_summary_vs_analysis.py  # 结果分析与性能图
│   └── config.json               # 配置文件（超参数）
│
├── runs/                         # 单次实验输出文件夹
│   ├── cifar10_resnet18_advaug_20251027_201912/
│   │   ├── best_model_resnet18.pth        # 模型权重文件（最优验证精度）
│   │   ├── events.out.tfevents...         # TensorBoard 日志文件
│   │   ├── test_result.json               # 测试集结果（Acc、Loss、EarlyStop等）
│   │   ├── train_log.csv # 每轮训练记录
│   │   └── training_curves_marked.png     # 训练过程曲线（标注 Best_Epoch）
│   ├── cifar100_resnet18_aug_20251027_203005/
│   │   └── ...（结构相同）
│   └── ...
|
├── runs_summary/                 # 汇总分析结果与可视化
│   ├── summary_parallel_*.csv
│   ├── model_performance_comparison.png
│   ├── CIFAR10_val_accuracy_compare_smooth.png
│   ├── CIFAR100_val_accuracy_compare_smooth.png
│   ├── overfit_vs_testacc.png
│   ├── time_vs_acc.png
│   ├── convergence_speed.png
│   └── model_summary_table.png


```



##  进入项目根目录

在命令行（终端）中输入以下指令，进入实验代码所在文件夹：

```bash
cd ./CIFAR_Project
```




---

## 四、运行方法

### 1️⃣ 单模型训练
```bash
python code/train.py --dataset cifar10 --model resnet18 --epochs 80 --batch_size 128 --learning_rate 0.001 --augment
```

**参数说明：**
| 参数 | 含义 |
|------|------|
| `--dataset` | 数据集名称（cifar10 / cifar100） |
| `--model` | 模型结构（simplecnn / resnet18 / vgg11 / vit_tiny） |
| `--epochs` | 训练轮数 |
| `--learning_rate` | 学习率 |
| `--augment` | 启用数据增强（Aug / AdvAug） |

---

### 2️⃣ 批量并行训练
运行所有模型组合（CIFAR10 / 100 × 多模型 × 增强策略）：
```bash
python code/multi_train_parallel.py
```

脚本会自动在 GPU 环境中依次运行实验，并将结果汇总。

输出文件：  
- 各模型训练日志 (`train_log.csv`, `test_result.json`)  
- 汇总结果表 (`runs_summary/summary_parallel_*.csv`)

---

### 3️⃣ 可视化与分析
绘制训练曲线与验证准确率：
```bash
python code/plot_logs_traning_curves.py
python code/plot_val_accuracy_compare.py
python code/plot_summary_vs_analysis.py
```

TensorBoard 可视化：
```bash
tensorboard --logdir runs
```

---

## 五、模型与训练设置

| 模型 | Epochs | 学习率 | 批大小 | 数据增强 |
|------|---------|--------|--------|-----------|
| SimpleCNN | 50 | 0.001 | 128 | Aug / AdvAug |
| ResNet18 | 80 | 0.001 | 128 | Aug / AdvAug |
| VGG11 | 100 | 0.0005 | 128 | Aug / AdvAug |
| ViT-Tiny | 150 | 0.0003 | 128 | Aug / AdvAug |

损失函数：交叉熵损失  
优化器：Adam  
早停策略：Patience = 10（验证集 10 轮无提升时终止）

---

## 六、主要输出文件说明

| 文件名 | 内容说明 |
|---------|-----------|
| `train_log.csv` | 每轮训练与验证的 loss / acc 记录 |
| `test_result.json` | 测试集性能与早停状态 |
| `summary_parallel_*.csv` | 各模型训练结果汇总 |
| `checkpoint_best.pth` | 最优权重 |
| `tensorboard_log/` | TensorBoard 日志文件 |
| `.png` | 可视化图像结果（曲线与对比） |

---

## 七、项目特点与亮点

- 多模型并行训练与自动记录  
- 支持两种数据增强策略（Aug / AdvAug）  
- 实现早停机制防止过拟合  
- 全流程可视化分析（TensorBoard + Matplotlib）  
- 完整可复现实验与性能评估体系  

---

## 八、作者信息

#**作者**：裴纪涵  
#**学校**：复旦大学  
**课程**：深度生成模型导论  
**日期**：2025 年 10 月  
**实验平台**：Cloud Studio（GPU T4）  


