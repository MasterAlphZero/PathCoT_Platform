# 基于PathCoT的病理视觉推理系统

*《大模型原理与技术》2026 年课程综合作业 · 02-Multimodal*

## 摘 要

病理视觉问答要求模型区分切片中可见的形态与证据不足的推断。本项目基于 LLaVA-1.5-7B 实现 PathCoT，依次执行图像描述、任务规划、角色观察、证据汇总和答案复核，并提供支持局部选区与分阶段输出的网页。本机在 RTX 3060（12 GB）上使用原提示词和未量化 FP16，完成 PathMMU Tiny Test 全部 921 题。输入完整选项后，直接回答达到 34.74%，本项目 PathCoT 复核后达到 36.26%，高 1.52 个百分点。交互示例采用 PathMMU 中的真实病理切片和原始视觉问答题。

关键词：病理视觉问答、LLaVA、PathCoT、证据复核、PathMMU

## 一、任务定义与方法概述

### 1.1 病理视觉问答

给定单张病理切片图像 I、文本问题 q，以及可选的候选集合 O，要求生成文本答案 y。候选集合存在时，y 应给出与图像证据相符的选项。开放问答要求区分直接观察、可能解释及证据缺口。例如，可描述细胞的聚集方式和染色情况。推断染色未提供的分子状态需要额外检测证据。

### 1.2 从直接生成到证据分解

直接视觉问答将图像与问题一次输入基础模型，在单次解码中完成观察、解释和组织答案。PathCoT 把观察与汇总分开，使图像描述、专家任务和最终回答均可复查。每一步仍可访问同一图像，因此下游模块能够重新查看视觉证据。生成文本也会引入偏差，后续模块可能沿用错误描述，复核也可能扩大共同偏差。

### 1.3 本文工作

本机版本改动集中在提示词、专家路由解析和部署，保留 PathCoT 的描述、规划、四类专家、聚合与复核流程。评测沿用 PathMMU 官方划分，并记录同一权重下直接候选和复核后答案。

## 二、数据准备与来源边界

### 2.1 当前本地数据

本机运行采用 PathMMU [5,9] 的 PathCLS / Tiny Test / No.100 原题，公开演示不转载数据集题目或标注原文。切片单独取自 SkinCancer 的开放存档，并按 CC BY 4.0 署名 [10]。此处仅展示单题的模型输出，不计作额外评测样本。

读取授权发布的 data.json，按 img 字段定位图像，按标注顺序拼接题干与选项。Atlas 与 PathCLS 的缺图以 source_img 作来源映射，补图后仅校验存在性和图像可读取性，保留原始划分、选项和标签。正式运行前检查选项标签顺序、答案是否合法、图像路径是否位于 images/，避免误把缺失样本当成模型失误。

### 2.2 图像与问题对齐

预处理首先校验图像可解码、尺寸不超限，再应用 EXIF 方向修正并转换为 RGB。局部分析使用修正后图像坐标 R = (x1, y1, x2, y2)，按半开区间裁剪，宽度为 x2-x1，高度为 y2-y1。后续图像编码始终使用同一张全图或裁剪图。所有输入问题保留原文字与选项排列，参考答案只传给评估器。

评测覆盖 PubMed、EduContent、Atlas 和 PathCLS 四个子集。Tiny Test 有 921 题，Test 有 6,901 题。复测保留原始选项顺序，参考答案仅用于离线评分 [5]。

四个子集分别侧重文献图像、教学题、图谱示例和病理分类。Tiny Test 的题数依次为 281、255、208、177；完整 Test 分别为 2,787、1,683、799、1,632。开发验证只用于选择规则。独立抽样按图像去重并排除已用于验证的图像，避免同一张图的多个题目跨组。

## 三、基础模型与图文融合

### 3.1 CLIP 图像编码

输入图像由 CLIP 处理器缩放短边后中心裁剪，得到 336×336 的 RGB 张量，对像素缩放并按通道标准化。视觉编码器采用 CLIP ViT-L/14，24 个视觉 Transformer 层。每边划分 24 个 14×14 图像块。取倒数第二层隐状态并移除 CLS 向量，最终得到 24×24 = 576 个图像 token，每个 token 为 1024 维 [3,4]。

### 3.2 图文投影与自回归解码

两层全连接投影把视觉向量映射到 Vicuna 的 4096 维词嵌入空间，中间采用 GELU。模型处理器按图像 token 数量扩展 <image> 占位符，模型把投影特征填入该位置，与问题的文本嵌入一起进入语言主干。

```text
Z = CLIP_{-2}(I)[1:]                 形状 576 × 1024
H = W2 · GELU(W1 · Z + b1) + b2      形状 576 × 4096
y_t = argmax P(y_t | I, q, y_<t)     贪心解码
```

模型服务设置 do_sample=False，每次调用最多新增 384 个 token。解码时截去输入 token，仅保留模型新生成后缀。中心裁剪可能丢失周边结构。放大网页不改变模型输入大小，用户选区会先改变视觉输入，再经过相同的图像处理流程。

三个处理步骤分别决定输入信号的空间、维度和输出条件：视觉塔取倒数第二层图块特征，去掉全局标记；两层投影将视觉特征映射到语言模型维度；语言模型再对图像标记和提示词做条件生成。336 像素是视觉塔处理尺寸，浏览器显示放大不会增加模型输入分辨率。选区重新裁剪并进入相同处理器，能让局部结构占据更多视觉图块，但也可能失去周围组织上下文。

模型服务的默认生成上限是 384 token，快速选择题协议的直接回答与最终候选均为 64 token。原提示词 FP16 复现另用 1,000 token 上限和贪心解码；不加载量化层。模型处理器先执行正常的图像缩放、裁剪和归一化，两种精度的速度和输出不应混作同一运行。

![PathCoT 推理架构](figures/pathcot-architecture-v2.png)

*图 1 根据 PathCoT 原论文图 1 重绘的推理流程。专家证据聚合与独立直接回答形成两条候选路径，复核时结合原图对照两路答案。*

## 四、PathCoT 推理算法

### 4.1 任务分解与专家路由

令 M(I,p) 为共享 LLaVA 在图像 I 和提示 p 下的生成。描述模块根据 q 得到图像观察 c，规划模块依据 I、q 和 c 产生待检查的任务列表。路由程序从规划文本中提取角色与任务，为具体任务分配对应专家提示。各角色只读取当前问题与自己的任务，可独立观察同一张图像。

*表 1 专家角色及其观察范围*

| 角色 | 可检查的视觉证据 | 边界 |
| --- | ---: | ---: |
| 细胞 | 细胞核外观、聚集及排列 | 缺少分割或倍率信息时避免虚报定量值 |
| 组织 | 组织排列与间质、细胞群边界 | 局部视野只能支持局部描述 |
| 器官 | 整体结构或组织分区线索 | 小视野中应说明器官结构证据不足 |
| 标志物 | 染色图案与可见证据 | 不能从 H&E 直接断定分子状态 |

原代码的路由仅匹配 Morphology Expert，规划提示使用 Organ Expert。新解析器统一角色名称，并保留对旧名称的兼容。解析时去除加粗标记、保留跨行任务，对以 N/A 或 Not required 等标记开始的任务跳过调用。规划未返回可解析任务时，聚合模块仍使用图像与描述继续回答。选择题在描述、规划与专家观察阶段只传入题干，聚合和复核再读取完整选项。

路由器只从规划结果中提取已知角色和明确任务，忽略未请求的角色。细胞与组织提示词分别聚焦核与细胞形态、组织空间关系；器官角色补充宏观结构；标志物角色仅描述可见染色定位与信号分布。在网页流程中，模型推理只共享同一张当前图像及各阶段传递的文字；角色差异来自提示词，重复判断不应视作多位独立专家的一致诊断。

### 4.2 聚合、对照与复核

聚合模块把图像、问题、摘要 c 与各专家观察 e_i 联合输入，生成候选 y_agg。完整流程另外以原问题直接生成 y_dir，再让复核模块对照原图检查两个候选。程序从复核文本中提取 Answer 部分并保留简短复核依据。为支持排错，保存规划文本、专家输出、两路候选和最终结果。

```text
c = M(I, P_caption(q))
T = parse(M(I, P_plan(q, c)))
e_i = M(I, P_expert(q, T_i))，i 属于选定角色
y_agg = M(I, P_summary(q, c, {e_i}))
y_dir = M(I, P_direct(q))
y_final = Extract(M(I, P_check(q, y_agg, y_dir)))
```

若规划调用 k 个专家，则直接问答、无复核与完整流程分别调用模型 1、3+k 和 5+k 次，其中 0 ≤ k ≤ 4。复核的额外代价是直接生成和候选比较两次调用，耗时还取决于输出长度。复核与专家使用共享权重，因此它们可能重复同一错误。

命令行换序复核把直接答案和专家候选分别放在 A、B 两个位置，再交换位置评分。令 d₁ 和 d₂ 为两次调用中「备选对原答案」的对数分数差，当前规则在 (d₁+d₂)/2 > 0 时才改判；两个候选相同便跳过比较。若选项含「以上」「前者」等位置依赖表达，则不交换顺序，避免改变题义。该设计减少选择字母位置对判断的影响，仍依赖同一模型读图。

## 五、PathMMU 基准对比

### 5.1 设备与实验设置

PathMMU 官方划分采用选项准确率。本机在 RTX 3060（12 GB）上使用未量化 FP16 的 LLaVA 和原提示词运行 Tiny Test。每阶段采用贪心解码，最多生成 1,000 token，部分权重由系统内存分担。PathCoT 的原始对照实验在 RTX 3090（24 GB）上运行，覆盖 Tiny Test 和 Test。

*表 2 不同设备下 PathCoT 的选项准确率。*

| 子集 | RTX 3090<br>24 GB<br>Tiny Test | RTX 3090<br>24 GB<br>Test | RTX 3060<br>12 GB<br>Tiny Test |
| --- | ---: | ---: | ---: |
| PubMed | 45.55% | 40.90% | 43.77% |
| EduContent | 39.22% | 40.17% | 33.73% |
| Atlas | 42.79% | 42.43% | 41.35% |
| PathCLS | 24.86% | 23.44% | 22.03% |
| 总体 | 39.20% | 36.75% | 36.26% |

### 5.2 RTX 3060 上的直接回答与 PathCoT

两种方法在同一台 RTX 3060（12 GB）上评估 PathMMU Tiny Test 的同一批 921 题。两轮使用相同的原图、题干、完整选项和未量化 FP16 LLaVA-1.5-7B。直接回答每题只生成一次。本项目 PathCoT 先汇总专家证据，再复核答案。两轮都按明确的选项字母计分。

*表 3 同一 RTX 3060 上的 FP16 直接回答与本项目 PathCoT。括号内为答对题数／题目总数。*

| 子集 | 直接回答 | 本项目 PathCoT | 提升（百分点） |
| --- | ---: | ---: | ---: |
| PubMed | 42.70%（120/281） | 43.77%（123/281） | +1.07 |
| EduContent | 32.94%（84/255） | 33.73%（86/255） | +0.78 |
| Atlas | 37.98%（79/208） | 41.35%（86/208） | +3.37 |
| PathCLS | 20.90%（37/177） | 22.03%（39/177） | +1.13 |
| **总体** | **34.74%（320/921）** | **36.26%（334/921）** | **+1.52** |

直接回答答对 320 题，PathCoT 复核后答对 334 题，净增 14 题（1.52 个百分点）。逐题比较中，PathCoT 将 94 道直答错题改对，另有 80 道直答正确的题在 PathCoT 中答错。PathCoT 在复核前的专家汇总阶段答对 319 题（34.64%）。

## 六、模块消融

阶段和专家消融在 RTX 3090（24 GB）上运行，以同一设备上的完整 PathCoT 为参照。阶段消融每次改变一个组件，专家消融每次去掉一个角色。所得差值反映单次改动的影响。

*表 4 RTX 3090 阶段消融。准确率（%），Tiny Test / Test。*

| 方法 | PubMed | EduContent | Atlas | PathCLS | Overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 去掉图像描述 | 44.13 / 39.76 | 36.86 / 38.27 | 40.38 / 40.55 | 23.16 / 22.79 | 37.24 / 35.47 |
| 使用通用图像描述 | 44.84 / 40.04 | 37.65 / 39.28 | 41.35 / 41.43 | 23.73 / 22.98 | 38.00 / 35.98 |
| 去掉专家分析 | 42.35 / 38.75 | 34.51 / 36.84 | 38.46 / 38.92 | 22.60 / 21.38 | 35.50 / 34.20 |
| 去掉答案复核 | 43.06 / 39.22 | 37.25 / 37.97 | 39.42 / 40.43 | 23.16 / 22.67 | 36.81 / 35.14 |
| 完整 PathCoT | 45.55 / 40.90 | 39.22 / 40.17 | 42.79 / 42.43 | 24.86 / 23.44 | 39.20 / 36.75 |

完整 PathCoT 在 Tiny Test / Test 上比去掉专家分析的变体高 3.70 / 2.55 个百分点，比去掉答案复核的变体高 2.39 / 1.61 个百分点。使用面向问题的图像描述后，总体准确率比通用描述高 1.20 / 0.77 个百分点。

*表 5 RTX 3090 专家消融。准确率（%），Tiny Test / Test。*

| 方法 | PubMed | EduContent | Atlas | PathCLS | Overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 去掉细胞专家 | 43.42 / 39.40 | 36.08 / 38.15 | 39.90 / 40.30 | 23.16 / 22.55 | 36.70 / 35.21 |
| 去掉组织专家 | 43.77 / 39.54 | 36.47 / 38.32 | 40.38 / 40.80 | 23.16 / 22.37 | 37.02 / 35.33 |
| 去掉器官专家 | 44.84 / 40.11 | 37.65 / 39.22 | 41.38 / 41.80 | 24.29 / 23.10 | 38.11 / 36.07 |
| 去掉标志物专家 | 44.13 / 39.94 | 37.25 / 38.80 | 40.87 / 41.55 | 23.73 / 22.86 | 37.57 / 35.81 |
| 完整 PathCoT | 45.55 / 40.90 | 39.22 / 40.17 | 42.79 / 42.43 | 24.86 / 23.44 | 39.20 / 36.75 |

移除细胞专家使总体准确率下降 2.50 / 1.54 个百分点，移除组织专家使其下降 2.18 / 1.42 个百分点。两组降幅大于移除器官或标志物专家时的降幅。

## 七、交互展示与复现

### 7.1 环境、模型和数据准备

在 Windows PowerShell 中获取项目并建立 Python 3.11 环境。以下命令适用于 CUDA 12.4。如果已有项目和同名环境，可以从安装依赖开始。

```powershell
git clone https://github.com/MasterAlphZero/PathCoT_Platform.git
cd PathCoT_Platform
conda create -n yrc_LLM python=3.11 -y
conda install -n yrc_LLM pytorch=2.5.1 torchvision=0.20.1 `
  pytorch-cuda=12.4 -c pytorch -c nvidia -y
conda run -n yrc_LLM python -m pip install -r requirements.txt `
  accelerate==1.5.2 huggingface-hub==0.36.2 bitsandbytes==0.50.2
conda run -n yrc_LLM python -c `
  "import torch; print(torch.__version__, torch.cuda.is_available())"
```

确认 CUDA 检查返回 True 后，从项目根目录下载固定版本的 LLaVA 权重。网页与离线评估使用这份权重。

```powershell
$weights = 'b234b804b114d9e37bb655e11cbbb5f5e971b7a9'
conda run -n yrc_LLM hf download llava-hf/llava-1.5-7b-hf `
  --revision $weights --local-dir models/llava-1.5-7b-hf
Set-Content models/llava-1.5-7b-hf/revision.txt $weights -Encoding ascii
```

复现 FP16 表格时，另行下载报告使用的处理器版本。按仓库的 data/DATASET.md 获取授权数据、补齐图像，将标注和图像放在 data/data.json 与 data/images/，再校验 Tiny Test。

```powershell
$processor = 'a272c74b2481d8aff3aa6fc2c4bf891fe57334fb'
conda run -n yrc_LLM hf download llava-hf/llava-1.5-7b-hf `
  --revision $processor --include "*config.json" "*tokens*.json" `
  "tokenizer.json" "tokenizer.model" "chat_template.json" `
  --local-dir models/llava-original-processor-a272c74
Set-Content models/llava-original-processor-a272c74/revision.txt `
  $processor -Encoding ascii
conda run -n yrc_LLM python -m scripts.evaluate_pathmmu data `
  --split test_tiny --check-only
```

### 7.2 工作台与真实模型回答

选择 PathMMU 的 PathCLS / Tiny Test / No.100 展示直接回答和换序复核。两轮使用同一张 395×395 像素的 SkinCancer 原始切片 [10]、同一个英语题干和全部 16 个选项。模型均为本机 LLaVA-1.5-7B（4 位量化），关闭采样；两路候选回答最多生成 64 token。标准答案仅在推理结束后打开核对。依数据申请条款，公开界面图和录像已遮去原题、选项及可能复述题目的分析文本，保留两次实测选项号与复核分数。

打开两个 PowerShell 窗口并进入项目根目录。准备好 yrc_LLM 环境和本地 LLaVA 权重后，在第一个窗口启动模型服务。

```powershell
conda run -n yrc_LLM --no-capture-output python -m scripts.cached_model_server `
  --model models/llava-1.5-7b-hf --quantization 4bit --port 8001
```

健康检查返回 ready: true 后，保持窗口 1 运行，在第二个窗口启动网页。

```powershell
Invoke-RestMethod http://127.0.0.1:8001/health
$env:PATHCOT_MODEL_URL = 'http://127.0.0.1:8001'
conda run -n yrc_LLM --no-capture-output python app_server.py
```

在浏览器打开 `http://127.0.0.1:5000/`，选择「LLaVA 真实推理」。上传图片或加载示例，输入问题并发送。关闭思考模式时直接回答。开启思考模式后选择「完整 PathCoT」，可查看分阶段结果。下文的录像示例使用「换序复核（选择题）」，两轮使用相同图像、题干、选项及答复上限。复现录像时，在窗口 2 启动网页前设置 `$env:PATHCOT_FAST_EVAL = '1'`。

直接回答调用 1 次模型，选 A；PathCoT 调用 5 次，最终选 D（Non-tumor epidermis），与数据集的参考答案 D 一致。该例用于呈现一次可检查的改判；样本是从答错后纠正的记录中选出的，不代表普遍改进。全量 FP16 对比结果见表 3。

![图 2　同一 PathMMU 样本：直接回答选 A（错误）](demo/direct-result.png)

*图 2　同一 PathMMU 样本：直接回答选 A（错误）*

![图 3　换序复核结束后的工作台：最终选 D（正确）](demo/pathcot-result.png)

*图 3　换序复核结束后的工作台：最终选 D（正确）*

![图 4　展开分析记录：专家观察、候选和换序复核](demo/review-stages.png)

*图 4　展开分析记录：专家观察、候选和换序复核*

![图 5　分析记录：独立保留直接回答与换序复核](demo/analysis-history.png)

*图 5　分析记录：独立保留直接回答与换序复核*

两种候选顺序的对数分数差：-0.437、+3.109。平均差 +1.336。采纳专家候选。 两轮分析均可在历史列表打开或导出 JSON，记录含原问题、回答及分析阶段；历史列表不会保存原始图像。

[操作录像](demo/pathcot-demo.webm) · [样本署名与许可](../examples/VQA4/SOURCE.md) · [安装与运行命令](../README.md#本地真实推理)

### 7.3 Tiny Test FP16 离线复现

按 7.1 节准备权重、处理器和数据后，在项目根目录依次执行两条命令。评估器直接加载本地 FP16 权重。先关闭网页的 4 位模型服务，释放显存。RTX 3060 使用 10 GiB 显存预算，逐题保存，可用同一输出目录续跑。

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

打开对应输出目录的 summary.json。直接回答的总体准确率读取 scores.Overall.direct_accuracy_pct，PathCoT 读取 scores.Overall.accuracy_pct。逐题结果保存在 predictions.jsonl。

### 7.4 局限

本机实验覆盖 Tiny Test 的全部 921 题。对比推理方法时，应使用相同的图像、题干和选项，并固定模型精度及生成上限，以区分专家证据和答案复核的作用。

## 八、结论

实现保留了 PathCoT 的专家分解与复核能力，并把原图和局部区域接到同一模型入口。在 RTX 3060（12 GB）上，FP16 PathCoT 在全量 Tiny Test 上达到 36.26%，比输入完整选项的直接回答高 1.52 个百分点。PathMMU 单题示例验证了从载入原题到保存两轮真实模型结果的流程：直接选 A，换序复核选 D。

## 参考资料

[1] CAI-testbooks. 大模型原理与技术课程综合作业仓库（2026）.

[2] CAI-testbooks. 方向 02：图形图像及多模态综合作业.

[3] Liu H, Li C, Li Y, Lee Y J. Improved Baselines with Visual Instruction Tuning. CVPR 2024.

[4] llava-hf. LLaVA-1.5-7B Hugging Face 模型与配置.

[5] Sun Y, et al. PathMMU: A Massive Multimodal Expert-Level Benchmark for Understanding and Reasoning in Pathology. ECCV 2024.

[6] Hu E J, et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.

[7] Dettmers T, et al. QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS 2023.

[8] Zhou J, Zuo Y, Feng S, et al. PathCoT: Chain-of-Thought Prompting for Zero-shot Pathology Visual Reasoning. arXiv:2507.01029v1, 2025.

[9] PathMMU 官方数据与补图说明.

[10] Kriegsmann K, Lobers F, Zgorzelski C, et al. Deep learning for the detection of anatomical tissue structures and neoplasms of the skin on scanned histopathological tissue sections [dataset]. heiDATA V1, 2022. DOI: 10.11588/data/7QCR8S. CC BY 4.0.
