# PathMMU 真实视觉问答示例

- 问题、原始选项及参考答案：[PathMMU](https://huggingface.co/datasets/jamessyx/PathMMU)，`PathCLS / test_tiny / No.100`，经授权取得后，程序从本机 `data/data.json` 读取原题与选项，顺序保持不变。根据 [PathMMU 申请条款](https://docs.google.com/forms/d/e/1FAIpQLSfbWXatC9j2bQ-X0NULngZf5ydqrBxV3UgrM-So4cypOIH9bQ/viewform)，仓库不附下载数据中的问题或标注；公开演示隐藏原题和选项。
- 切片来源：Katharina Kriegsmann、Fritjof Lobers、Christiane Zgorzelski 等，SkinCancer，heiDATA V1，DOI [10.11588/data/7QCR8S](https://doi.org/10.11588/data/7QCR8S)，CC BY 4.0。原文件为 `data/tiles/nontumor_skin_epidermis_epidermis/nontumor_skin_epidermis_epidermis_ws_44_61.jpg`，从原始 heiDATA 归档公开下载并核对 SHA-256，与本机对应原图完全一致；随仓库分发时只改文件名。两轮推理均使用完整图像。
- 数据集参考答案仅在示例库展开，未传给模型。演示挑选了有纠错的单题，不代表总体准确率。

图像 SHA-256：`e90d0106dac41e7e4179bbc7def9224486493386c6601c1a04e8567514ccfdc5`。
