# 基于 PathCoT 的病理视觉推理系统

PathCoT 将病理图像问答分为图像描述、专家规划、证据汇总和答案复核。项目提供本地网页工作台、LLaVA 模型服务及 PathMMU 命令行评估。

[操作录像](docs/demo/pathcot-demo.webm) · [界面截图](docs/demo/pathcot-demo-screen.png) · [课程报告](docs/PathCoT-课程报告.md)

## 环境准备

以下以 Windows PowerShell 和 NVIDIA CUDA 为例。除 `git clone` 外，命令均在仓库根目录执行。已有 `yrc_LLM` 环境时，跳过创建环境的命令。

```powershell
git clone https://github.com/MasterAlphZero/PathCoT_Platform.git
cd PathCoT_Platform
conda create -n yrc_LLM python=3.11 -y
```

真实推理和离线评估使用 CUDA 版 PyTorch。以下版本与报告使用的环境一致，CUDA 安装命令可查阅 [PyTorch 历史版本](https://pytorch.org/get-started/previous-versions/#v251)。

```powershell
conda install -n yrc_LLM pytorch=2.5.1 torchvision=0.20.1 pytorch-cuda=12.4 -c pytorch -c nvidia -y
conda run -n yrc_LLM python -m pip install -r requirements.txt accelerate==1.5.2 huggingface-hub==0.36.2 bitsandbytes==0.50.2
conda run -n yrc_LLM python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

下载平台和评估共用的 [LLaVA-1.5-7B 权重](https://huggingface.co/llava-hf/llava-1.5-7b-hf)。报告的复现脚本会读取 `revision.txt` 记录权重版本。

```powershell
$weights = 'b234b804b114d9e37bb655e11cbbb5f5e971b7a9'
conda run -n yrc_LLM hf download llava-hf/llava-1.5-7b-hf --revision $weights --local-dir models/llava-1.5-7b-hf
Set-Content models/llava-1.5-7b-hf/revision.txt $weights -Encoding ascii
```

## 本地真实推理

两个 PowerShell 窗口都进入仓库根目录。网页使用 4 位 LLaVA，可在 RTX 3060（12 GB）上运行。

**窗口 1 启动模型服务**

```powershell
conda run -n yrc_LLM --no-capture-output python -m scripts.cached_model_server `
  --model models/llava-1.5-7b-hf --quantization 4bit --port 8001
```

看到 `LLaVA ready` 后，保持窗口 1 运行。

**窗口 2 检查模型并启动网页**

```powershell
Invoke-RestMethod http://127.0.0.1:8001/health
$env:PATHCOT_MODEL_URL = 'http://127.0.0.1:8001'
conda run -n yrc_LLM --no-capture-output python app_server.py
```

健康检查应返回 `ready: true`。打开 [本地工作台](http://127.0.0.1:5000/)，选择「LLaVA 真实推理」，上传图像或加载本地示例，再输入问题并发送。关闭思考模式可直接回答，开启后选择「完整 PathCoT」可查看分阶段结果。

录屏使用「换序复核（选择题）」模式。复现录屏时，在窗口 2 启动网页前设置 `$env:PATHCOT_FAST_EVAL = '1'`，按[数据获取指南](data/DATASET.md)准备本地数据后加载 No.100 示例。录屏中的样本署名见 [PathMMU 示例来源](examples/VQA4/SOURCE.md)。

## Demo

仅查看演示界面时，创建 Python 环境后安装下面三个依赖，再启动网页。打开 [本地工作台](http://127.0.0.1:5000/) 后选择「演示模式」。此模式可以在没有 CUDA、模型权重或 PathMMU 的电脑上使用。

```powershell
conda run -n yrc_LLM python -m pip install "Flask>=3.1,<4" "Pillow>=11,<14" "requests>=2.32,<3"
conda run -n yrc_LLM --no-capture-output python app_server.py
```

## PathMMU 命令行评估

### 1. 准备数据和 FP16 处理器

按[数据获取指南](data/DATASET.md)准备获授权的 `data/data.json` 和 `data/images/`。下载报告所用的处理器版本，随后校验 Tiny Test 的 921 道题及图像路径。

```powershell
$processor = 'a272c74b2481d8aff3aa6fc2c4bf891fe57334fb'
conda run -n yrc_LLM hf download llava-hf/llava-1.5-7b-hf --revision $processor `
  --include "*config.json" "*tokens*.json" "tokenizer.json" "tokenizer.model" "chat_template.json" `
  --local-dir models/llava-original-processor-a272c74
Set-Content models/llava-original-processor-a272c74/revision.txt $processor -Encoding ascii
conda run -n yrc_LLM python -m scripts.evaluate_pathmmu data --split test_tiny --check-only
```

### 2. 复现 Tiny Test 的两组 FP16 结果

在 RTX 3060（12 GB）上顺序执行两组评估。评估器直接加载未量化 FP16 权重，部分权重由系统内存分担。开跑前关闭网页所用的 4 位模型服务，让出显存。两组评估使用同一批图像、题干和完整选项，均采用贪心解码，每次生成最多 1,000 token。

| 方法 | 答对 / 总题数 | 准确率 |
| --- | ---: | ---: |
| 直接回答（单次生成） | 320 / 921 | 34.74% |
| 本项目 PathCoT（复核后） | 334 / 921 | **36.26%** |

**直接回答**

```powershell
conda run -n yrc_LLM --no-capture-output python -u `
  -m scripts.evaluate_fp16_direct_pathmmu data --split test_tiny `
  --gpu-memory 10GiB --output output/pathmmu/reproduce_direct_fp16_tiny
```

**本项目 PathCoT**

```powershell
conda run -n yrc_LLM --no-capture-output python -u `
  -m scripts.evaluate_original_pathmmu data --split test_tiny `
  --gpu-memory 10GiB --output output/pathmmu/reproduce_pathcot_fp16_tiny
```

`predictions.jsonl` 逐题落盘。中断后用相同命令和输出目录续跑，每个目录运行一个评估进程。直接回答读取 `summary.json` 的 `scores.Overall.direct_accuracy_pct`，PathCoT 读取另一目录的 `scores.Overall.accuracy_pct`。完整 Test 用 `--split test` 和新的输出目录。

<details>
<summary>补充实验：4 位／8 位量化与换序复核</summary>

量化实验使用独立模型进程。在一个窗口启动下述服务，待就绪后在另一窗口执行对应评估命令。

```powershell
conda run -n yrc_LLM --no-capture-output python -m scripts.cached_model_server `
  --model models/llava-1.5-7b-hf --quantization 4bit --port 18001
conda run -n yrc_LLM --no-capture-output python -u -m scripts.evaluate_pathmmu data --split test_tiny --fast --output output/pathmmu/quantized_test_tiny
```

`--subset` 可选完整子集，`--split test` 可评估正式 Test，复跑其它配置时使用新的输出目录。报告的 34.74% 和 36.26% 使用上面的 FP16 命令。

两种实验复核都让专家先查看图像并给出备选，再由同一模型分别对两个候选顺序评分。`--review verified` 要求两个顺序都支持备选；`--review order_mean` 将两个顺序的对数胜算差取平均，均值大于零时才覆盖可解析的原始直接答案。先在与测试图像分离的 `val` 开发样本中验证：

```powershell
conda run -n yrc_LLM --no-capture-output python -u -m scripts.evaluate_pathmmu data --split val --fast --review verified --output output/pathmmu/verified_val
```

开发集结果不能用于替代正式测试结果。测试启用换序平均规则时，可使用如下命令，输出目录与默认复核分开：

```powershell
conda run -n yrc_LLM --no-capture-output python -u -m scripts.evaluate_pathmmu data --split test_tiny --fast --review order_mean --output output/pathmmu/order_mean_test_tiny
```

完整 Test 使用 `--split test` 和 `output/pathmmu/order_mean_test`。两个划分都保持同一规则。已有评测进程时不要在同一个输出目录启动第二个进程。较早的参考病例与权重校准试验采用了另一批样本和不同的复核规则。

### 完整专家流程复测

`--review restored` 在直接回答之外执行面向问题的描述、角色规划、专家观察、证据汇总和答案复核。`--review restored_order_mean` 保留相同的专家流程，改用换序评分复核。运行 `--split val` 时同时记录两种复核和无复核的结果，供开发集选型。最终直接回答与专家汇总使用相同的答案生成上限。

将模型进程的 `--quantization 4bit` 改为 `--quantization 8bit` 可复测更高精度的 LLaVA。给不同量化方式使用不同输出目录，例如八位量化验证：

```powershell
conda run -n yrc_LLM --no-capture-output python -u -m scripts.evaluate_pathmmu data --split val --fast --review restored --output output/pathmmu/restored_val_8bit
```

选定方案后，把 `--split val` 改成 `--split test_tiny`，并另设输出目录。Windows 上如需异常自动续跑，可以在模型端口空闲时调用 `python -m scripts.pathmmu_supervisor --split test_tiny --fast --review restored --quantization 8bit --output output/pathmmu/restored_test_tiny_8bit`；它只启动模型进程和评估进程。

### 区分性证据重排

这项命令行实验先让专家指出各选项可用哪些可见特征区分，再让模型对原图重新核实这些特征。最终按候选选项的得分差决定保留还是替换原始直接答案。评分分别使用原图、原图加专家证据，两组采用同样的选项换序。实验不使用参考病例或标准答案作为提示词。

启动前面的 4 位缓存模型进程后运行：

```powershell
conda run -n yrc_LLM --no-capture-output python -u -m scripts.evaluate_evidence_rerank data --output output/pathmmu/evidence_rerank
```

`protocol.json` 在推理前固定 80 道验证题和 128 道独立 Test 抽样题。先在验证集选规则；专家证据设置只有同时超过原始直接回答和最佳无证据评分规则，才进入已固定的 Test 抽样。抽样结果不代表全量 Test 或 Tiny Test。进度保存于 `development.jsonl` 和 `test.jsonl`，中断后使用相同命令续跑。

</details>

## 代码结构

- `app_server.py` 和 `frontend/` 提供 Flask API、工作台、图像选择和分阶段结果。
- `backend/` 提供模型服务调用和 PathCoT 编排。
- `method/` 和 `visual_engine/` 提供 PathCoT 提示词和 FP16 视觉引擎。
- `scripts/` 提供模型服务、缓存和命令行评估。

![PathCoT 推理架构](docs/figures/pathcot-architecture-v2.png)
