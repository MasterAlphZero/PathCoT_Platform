# 基于PathCoT的病理视觉推理系统

《大模型原理与技术》2026 年课程综合作业 · 02-Multimodal

系统输入单张病理图像和文本问题，使用 LLaVA-1.5-7B 实现直接视觉问答与 PathCoT 分阶段推理。网页提供图像浏览、区域裁剪、多轮对话，以及分析阶段和最终回答的流式展示。

![基于共享 LLaVA 权重的 PathCoT 推理架构](docs/figures/pathcot-architecture-v2.png)

架构图根据 PathCoT 原论文的图 1 重绘。系统按问题路由细胞、组织、器官和标志物角色，再汇总观察。直接回答由原图和问题独立生成，复核阶段结合原图比较两路候选。四种角色共享一套模型权重。[PathCoT 论文](https://arxiv.org/abs/2507.01029)

## Demo

在仓库根目录配置一次 Python 环境。Windows 环境示例：

```powershell
conda create -n yrc_LLM python=3.11 -y
conda run -n yrc_LLM python -m pip install -r requirements.txt
```

此后每次用这一条命令启动网页 Demo：

```powershell
conda run -n yrc_LLM --no-capture-output python app_server.py
```

打开 [本地 Demo](http://127.0.0.1:5000/)，选择「演示模式」，加载示例或上传自己的图片，输入问题后点击「发送」。内置样本是模拟组织图，可用于检查上传、缩放、区域选择和分阶段对话。演示模式使用固定流程提示，真实推理需要另启模型服务。

## 真实推理

安装与 NVIDIA 驱动匹配的 [CUDA 版 PyTorch](https://pytorch.org/get-started/locally/)，然后安装模型依赖并下载权重：

```powershell
conda run -n yrc_LLM python -m pip install -r requirements-model.txt
conda run -n yrc_LLM hf download llava-hf/llava-1.5-7b-hf --local-dir models/llava-1.5-7b-hf
```

在单独终端启动模型服务：

```powershell
conda run -n yrc_LLM --no-capture-output python -m scripts.cached_model_server --model models/llava-1.5-7b-hf --quantization 4bit
```

模型就绪后，在 Demo 中切换到「LLaVA 真实推理」。关闭「思考模式」时直接问答，开启时按顺序返回描述、路由、专家观察、聚合与复核阶段的可检查输出。网页可导出本轮分析。项目使用公开的 LLaVA-1.5-7B 权重做零样本推理。[模型卡](https://huggingface.co/llava-hf/llava-1.5-7b-hf)

## 数据与评估

评估使用 PathMMU 官方 Tiny Test 和 Test 划分，包含 PubMed、EduContent、Atlas 和 PathCLS。通过官方发布和各数据源授权取得所需数据，把 data.json 与 images/ 放在 data/ 下。服务校验图像格式及像素数，修正 EXIF 方向并转换为 RGB。评测保留原题与原选项顺序，参考答案仅供离线评分。[PathMMU 数据与来源说明](https://huggingface.co/datasets/jamessyx/PathMMU)

```powershell
conda run -n yrc_LLM python -m scripts.evaluate_pathmmu data --split test_tiny --check-only
conda run -n yrc_LLM --no-capture-output python -m scripts.evaluate_pathmmu data --split test_tiny
```

准备好完整 Test 图像后，将 test_tiny 改为 test。评估器在同一设置下比较直接候选与完整 PathCoT，计算四选一准确率并逐题写入 output/pathmmu/。同一运行配置下，重复执行评估命令可从已有记录续跑。Windows 上也可直接运行 python -m scripts.pathmmu_supervisor，由它管理 Tiny Test 所用进程。对比与消融结果在课程报告中呈现。

## 实现与优化

| 内容 | 实现 |
| --- | --- |
| 图像输入 | 支持单张 PNG、JPEG、TIFF、WebP。原始分辨率用于浏览和区域裁剪，模型对全图或所选区域进行标准尺寸预处理。 |
| 推理流程 | 支持直接问答、专家证据聚合和双候选复核。专家路由兼容器官角色的命名，描述和专家观察阶段只读选择题题干。 |
| 推理效率 | 使用 NF4 量化压低显存需求。同一图像在模型调用间复用视觉特征和预处理结果。 |
| 部署 | 原生 HTML、CSS 和 JavaScript 前端，Flask 接口通过 SSE 回传分析摘要与结果，模型在独立本地进程运行。 |
| 当前范围 | 课程原型聚焦单张病理图像。多图、视频帧采样、投影层更新及 LoRA 微调留待后续工作。 |

## 代码目录

- frontend/ · 图像浏览器、对话与分析展示
- app_server.py · Web 服务、图像校验和 SSE
- backend/pipeline.py、method/PathCoT_prompt.py · 推理编排与提示
- scripts/ · LLaVA 服务、缓存、评测和断点恢复
- examples/ · 可公开的模拟组织图和示例问题

本系统用于课程演示和研究评估。
