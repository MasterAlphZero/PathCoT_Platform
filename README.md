# 基于PathCoT的病理视觉推理系统

本地运行的 HTML / CSS / JavaScript 前端、Flask API 与独立 LLaVA 模型服务。界面参照原 Gradio 平台的蓝白风格，左侧上传与浏览病理图像，右侧进行多轮对话。

![PathCoT 推理架构](docs/figures/pathcot-architecture-v2.png)

## Demo

[观看操作演示（WebM）](docs/demo/pathcot-demo.webm) · [界面截图](docs/demo/pathcot-demo-screen.png)

在仓库根目录执行以下命令。已有 `yrc_LLM` 时跳过创建环境；仅体验演示模式无需 CUDA 或模型权重。

```powershell
conda create -n yrc_LLM python=3.11 -y
conda run -n yrc_LLM python -m pip install -r requirements.txt
conda run -n yrc_LLM --no-capture-output python app_server.py
```

启动后，在浏览器地址栏输入 `http://127.0.0.1:5000/`，在本机准备获授权的 PathMMU 数据后，可加载对应切片和原始选择题，或上传自己的 PNG、JPEG、TIFF、WebP 图像。可以缩放和框选原图区域，开启思考模式查看分阶段输出，关闭时直接问答。分析可导出为 JSON 或可打印 HTML；最多保留 30 条浏览器记录。录像记录了真实 LLaVA 推理：同一题直接回答选 A，换序复核选 D，与参考答案 D 一致。公开视频隐藏数据集题干和选项，只展示真实模型的作答结果。样本署名见 [PathMMU 示例来源](examples/VQA4/SOURCE.md)。

## 本地真实推理

先为 `yrc_LLM` 安装适配本机 CUDA 驱动的 PyTorch，再下载 [LLaVA-1.5-7B](https://huggingface.co/llava-hf/llava-1.5-7b-hf) 权重。以下为实测权重版本；`revision.txt` 供 FP16 实验记录版本。

```powershell
conda run -n yrc_LLM hf download llava-hf/llava-1.5-7b-hf --revision b234b804b114d9e37bb655e11cbbb5f5e971b7a9 --local-dir models/llava-1.5-7b-hf
Set-Content models/llava-1.5-7b-hf/revision.txt b234b804b114d9e37bb655e11cbbb5f5e971b7a9 -Encoding ascii
conda run -n yrc_LLM --no-capture-output python -m scripts.cached_model_server --model models/llava-1.5-7b-hf --quantization 4bit
```

等模型服务的 `http://127.0.0.1:8001/health` 返回 `ready: true`，在另一个终端执行 Web 启动命令，选择「LLaVA 真实推理」。每个阶段返回一段可查看的观察或答案摘要。切换图像、选区或推理流程后，后续请求使用新的对话上下文。

要复现实录中的两种推理方式，在启动 Web 的 PowerShell 里设定 `$env:PATHCOT_FAST_EVAL = '1'`，再运行 `conda run -n yrc_LLM --no-capture-output python app_server.py`。按数据获取指南准备本地数据，在示例库打开 PathMMU No.100；使用同一原图和原题，先关闭思考模式运行直接回答，再打开思考模式并选择「换序复核（选择题）」。此流程只使用当前题目，参考答案不传给模型。

## 数据准备

PathMMU 的访问申请、Atlas 和 PathCLS 补图、文件结构及校验命令见 [数据获取指南](data/DATASET.md)。

## PathMMU 命令行评估

Tiny Test（921 题）和 Test（6,901 题）只需要 LLaVA 模型进程和评估命令。运行实验无需启动网页。使用 `--check-only` 核对数据时连模型进程也不需要。

```powershell
conda run -n yrc_LLM python -m scripts.evaluate_pathmmu data --split test_tiny --check-only
conda run -n yrc_LLM python -m scripts.evaluate_pathmmu data --split test --check-only
```

在一个终端启动缓存模型进程：

```powershell
conda run -n yrc_LLM --no-capture-output python -m scripts.cached_model_server --model models/llava-1.5-7b-hf --quantization 4bit --port 18001
```

看到 `ready: true` 后，在另一个终端运行评估。示例使用两组相同的 64 token 答案生成上限，按题保存结果。

```powershell
conda run -n yrc_LLM --no-capture-output python -u -m scripts.evaluate_pathmmu data --split test_tiny --fast --output output/pathmmu/test_tiny
conda run -n yrc_LLM --no-capture-output python -u -m scripts.evaluate_pathmmu data --split test --fast --output output/pathmmu/test
```

`--subset` 可指定完整子集。中断后使用同一条命令和输出目录续跑；`protocol.json` 会核对数据、样本、代码和模型设置。`predictions.jsonl` 逐题保存，`summary.json` 给出配对准确率差、双侧精确 McNemar 检验，以及按图像分组的配对检验。使用默认 `--review candidate` 时，评估的是原有 PathCoT 复核。两个实验可以顺序运行，避免同时争用显卡。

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

### 原提示词与未量化 FP16 复测

这一入口直接加载本地 LLaVA-1.5-7B，并复用原始 PathCoT 的图像描述、专家规划、专家任务、证据汇总、直接回答和复核提示词。各阶段均使用贪心解码，最多生成 1,000 token；输入保留原始题干、选项和完整图像，由 LLaVA 处理器执行正常的图像预处理。直接回答调用与原始代码一致，仅传入题干；因此不要把这条直接回答对照与其它实验中显式传入选项的基线混用。

沿用前面的本地权重，并下载 `a272c74` 版处理器文件。该实验不需要启动网页或独立模型服务。

```powershell
conda run -n yrc_LLM hf download llava-hf/llava-1.5-7b-hf --revision a272c74 --include "*config.json" "*tokens*.json" "tokenizer.json" "tokenizer.model" "chat_template.json" --local-dir models/llava-original-processor-a272c74
Set-Content models/llava-original-processor-a272c74/revision.txt a272c74b2481d8aff3aa6fc2c4bf891fe57334fb -Encoding ascii
```

执行评测：

```powershell
conda run -n yrc_LLM --no-capture-output python -u -m scripts.evaluate_original_pathmmu data --split test_tiny --gpu-memory 10GiB --output output/pathmmu/original_fp16_tiny
```

RTX 3060 的 12 GB 显存放不下全部 FP16 权重，`--gpu-memory 10GiB` 将部分 FP16 权重放在系统内存，运行时调入显卡。有足够显存时可用 `--gpu-memory all` 全部放在显卡上，并使用新的输出目录。实验逐题写入断点，重复相同命令即可续跑。正式 Test 用 `--split test` 和另一个输出目录。

## 课程报告与代码结构

[课程报告 Markdown 版](docs/PathCoT-课程报告.md) · [课程 PR #100（含 PDF）](https://github.com/CAI-testbooks/LLM-Course/pull/100)

- `frontend/`：原生页面、Canvas 图像浏览与对话。
- `app_server.py`：本地 Web 服务、图像校验与 SSE 接口。
- `backend/`：PathCoT 编排、模型服务调用和实验性复核。
- `method/`、`visual_engine/`：原方法提示词和视觉引擎。
- `scripts/`：模型服务、视觉缓存、命令行评估和断点恢复。
- `examples/`、`docs/demo/`：PathMMU 与 PathOPEN 的真实示例、界面录像及截图。

项目使用公开权重进行零样本推理。专家角色共享同一模型，不是分别训练的专家。当前实现聚焦单张图像；多图、视频及模型微调未纳入本次实验。
