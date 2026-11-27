# PathMMU 数据获取指南

本项目的评估使用 PathMMU 的 `test_tiny` 和 `test` 划分，覆盖 PubMed、EduContent、Atlas 和 PathCLS。网页 Demo 可以使用内置模拟图像。

## 1. 获取基础数据

1. 登录 Hugging Face，填写 PathMMU 页面上的申请表并接受数据使用条款。申请表邮箱须与 Hugging Face 账号邮箱一致。获批后从文件页下载 `data.json` 和 `images.zip`。[PathMMU 申请入口](https://huggingface.co/datasets/jamessyx/PathMMU) · [文件列表](https://huggingface.co/datasets/jamessyx/PathMMU/tree/main)
2. 把 `data.json` 放在项目的 `data/` 下。解压 `images.zip`，把解压后的 `images/` 放到 `data/`，使标注中 `img` 指向的文件可在 `data/images/` 下找到。基础包包含 PubMed 和 EduContent 图像，也包含部分 PathCLS 图像。[官方数据说明](https://github.com/PathMMU-Benchmark/PathMMU#data-acquisition)

```text
PathCoT_Platform/
└── data/
    ├── DATASET.md
    ├── data.json
    └── images/
        └── <标注中 img 指定的文件>
```

## 2. 补齐 Atlas 和 PathCLS

在 `data.json` 中找到要评估的子集和划分。对缺图条目，`source_img` 是图像在原始来源中的相对路径，`img` 是评估器读取的目标文件名。按 `source_img` 找到对应原图，再按 `img` 写入 `data/images/`，保留标注中的文件名和目录层级。对 TIFF 原图，若目标名为 JPEG，需转换图像格式。保留 `data.json` 和已有图像，以便在同一评测配置下续跑。[PathMMU 官方补图指南](https://github.com/PathMMU-Benchmark/PathMMU/blob/main/data/instructions.md)

- **Atlas** 使用官方指南指定的 ARCH `books_set`。在 ARCH 页面获取相应包，解压后按 `source_img` 匹配图像。引用要求见官方补图指南。[ARCH 下载页](https://warwick.ac.uk/fac/cross_fac/tia/data/arch/)
- **PathCLS** 根据 `source_img` 指向的来源获取原图。PatchCamelyon 图像随基础包提供。获批下载页提供 `construct_pathcls.py` 作为路径映射和 TIFF 转 JPEG 的参考。使用前按实际解压位置设置源目录，并检查脚本的输入与输出路径。[官方补图指南](https://github.com/PathMMU-Benchmark/PathMMU/blob/main/data/instructions.md#pathcls-subset)

| PathCLS 来源 | 获取入口 |
| --- | --- |
| CRC-100K | [Zenodo，下载 NCT-CRC-HE-100K.zip](https://zenodo.org/records/1214456) |
| SICAPv2 | [Mendeley Data](https://data.mendeley.com/datasets/9xxm58dvs3/1) |
| BACH | [ICIAR 2018 BACH 数据集](https://iciar2018-challenge.grand-challenge.org/Dataset/) |
| Osteo | [PLOS ONE 论文与数据链接](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0210706) |
| SkinCancer | [heiDATA](https://heidata.uni-heidelberg.de/dataset.xhtml?persistentId=doi:10.11588/data/7QCR8S) |
| MHIST | [官方申请页，提交表单后通过邮件获取下载链接](https://bmirds.github.io/MHIST/) |
| WSSS4LUAD | [Grand Challenge](https://wsss4luad.grand-challenge.org/) |
| LC25000 | [数据集官方仓库](https://github.com/tampapath/lung_colon_image_set) |

按各来源的许可获取和使用图像。`data.json`、图像、归档包和补图记录留在本机的 `data/`。

## 3. 校验后评估

在项目根目录执行。`--check-only` 检查题目数量、选项和图像文件路径，无需启动模型。

```powershell
conda run -n yrc_LLM python -m scripts.evaluate_pathmmu data --split test_tiny --check-only
conda run -n yrc_LLM python -m scripts.evaluate_pathmmu data --split test --check-only
```

本项目的四子集评估协议要求 Tiny Test 共 921 题、Test 共 6,901 题。缺图时，检查命令按子集报告缺失的图像文件数。同一张图像可对应多道题。可用 `--subset Atlas` 单独核对一个子集，或重复传入 `--subset` 核对多个子集。需要全量对比时，使用四个子集均校验通过的划分。

数据就绪后，按 [项目 README](../README.md) 启动服务，再去掉 `--check-only` 运行评估。
