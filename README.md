# FinalMLP CTR 复现实验

在 ReChorus 上复现 FinalMLP，并与 DeepFM、DCN 在 MovieLens-1M 和 MIND-Large 上对比。每个数据集内，三种模型使用相同的数据划分和训练批大小，按验证集 AUC 选取检查点。

## 测试集结果

| 数据集 | 模型 | 最佳轮次 | AUC ↑ | Log Loss ↓ |
| --- | --- | ---: | ---: | ---: |
| MovieLens-1M | FinalMLP | 4 | **0.78951059** | **0.54758090** |
| MovieLens-1M | DeepFM | 6 | 0.76928620 | 0.75844371 |
| MovieLens-1M | DCN | 2 | 0.77891589 | 0.94447774 |
| MIND-Large | FinalMLP | 2 | **0.67312910** | **0.15694584** |
| MIND-Large | DeepFM | 3 | 0.67028848 | 0.16844456 |
| MIND-Large | DCN | 3 | 0.63809615 | 0.16703118 |

以上为随机种子 0 的单次运行。完整验证集和测试集指标见 [metrics.csv](results/ctr-seed0/metrics.csv)。[六组实测日志](results/ctr-seed0/)包含训练记录与对应的控制台输出，统一为 UTF-8 并改用相对路径。[命令清单](results/ctr-seed0/commands.jsonl)每行是一条命令的参数数组，保留实测超参数，路径按下方目录布局调整。

## Windows PowerShell 复跑

准备 Git、Python 3.13 和支持 CUDA 12.4 的 NVIDIA 驱动。实测环境为 Windows、Python 3.13.5、PyTorch 2.6.0+cu124、RTX 4060 Laptop GPU。以下命令在本项目根目录执行。已有同版本 ReChorus 时，可复用 checkout 并修改 `$repo`。

### 1. 获取框架和依赖

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$env:PYTHONUTF8 = '1'
$repo = 'vendor/ReChorus'
New-Item -ItemType Directory -Force vendor | Out-Null
git clone https://github.com/THUwangcy/ReChorus.git $repo
git -C $repo checkout --detach c164ec4303cc20ddcfbd1b57de366a481811d1e5

python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install --index-url https://download.pytorch.org/whl/cu124 'torch==2.6.0'
& $python -m pip install -r requirements.txt
& $python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
```

### 2. 下载和预处理

```powershell
New-Item -ItemType Directory -Force logs | Out-Null
& $python -u download_data.py *> logs/download-data.log
& $python -u prepare_movielens.py --repo $repo *> logs/preprocess-ML_1MCTR.log
& $python -u prepare_mind.py *> logs/preprocess-MINDCTR.log
```

下载脚本在 `archives/` 中校验原始 ZIP 文件的 SHA-256，预处理生成 `data/ML_1MCTR/` 与 `data/MINDCTR/`。MIND-Large 预处理需要数 GB 临时磁盘空间。

- **MovieLens-1M** 使用 [GroupLens 原始评分](https://grouplens.org/datasets/movielens/1m/)。评分 ≥ 4 标为正例。先做正例 5-core，再按时间跨度的 80% 和 90% 划分。验证集和测试集去除训练未见用户与条目，时间特征固定使用 Asia/Shanghai。脚本复用 ReChorus Notebook 的 CTR 单元，并修复中间导出和条目 ID 匹配。
- **MIND-Large** 使用 [Recommenders 固定版本镜像](https://huggingface.co/datasets/Recommenders/MIND/tree/2115068f457b577f93a268fffe22373e45727d89)的原始训练和验证归档。合并有标签归档并做点击正例 5-core，前六天训练，后续曝光按时间和读入顺序排序后对半分给验证及测试。同一次曝光的候选保持在同一部分，验证及测试均去除训练未见用户与新闻。

样本数量和划分核验见 [数据处理日志](results/preprocessing/)。

### 3. 训练并汇总

```powershell
& $python -u run_experiments.py --repo $repo --dataset ML_1MCTR --epochs 10 --patience 3 --seed 0 --run-id ctr-seed0
& $python -u run_experiments.py --repo $repo --dataset MINDCTR --epochs 3 --patience 3 --seed 0 --run-id ctr-seed0
```

脚本从指定版本的 ReChorus CTR 示例读取模型参数。FinalMLP 使用 4 个融合头。MovieLens-1M 与 MIND-Large 的训练批大小分别为 1,024 与 16,384。训练沿用框架模型、Adam 优化器和 AUC/Log Loss 实现。内存映射缓存和向量化组批用于处理 MIND-Large 的全量样本。

新运行的日志、命令、指标和检查点写入 `runs/ctr-seed0/`，相同 `--run-id` 会跳过已正常完成的组合。发布目录中的 `results/` 保存历史实测记录。`.gitignore` 排除了新的运行输出、模型权重、缓存、数据、下载归档、虚拟环境及上游框架 checkout。

## 论文

Mao et al., *FinalMLP: An Enhanced Two-Stream MLP Model for CTR Prediction*, AAAI 2023. [DOI](https://doi.org/10.1609/aaai.v37i4.25577)

