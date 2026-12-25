# v0.3.0-preview.2

预览版延续五个固定回放和同岗条件核对。已知样本回归与独立新题验收分开记录，仍需验证泛化能力。

## 这次可以试什么

- 直接下载 **TRY_RAG.html**，保存到本地后用浏览器打开。输入「RAG 加分」核对来源，再输入「Rust」观察拒答。九份岗位均为合成样本，输入只在浏览器内处理。
- 下载 **rag-project.zip**，解压后从 README 进入 Python 项目和固定回放。**SHA256SUMS.txt** 提供两个附件的 SHA-256 校验值。
- GitHub Actions 检查浏览器与 Python 的 BM25 排序和分数，运行公开单测，验证清单、回放和解压后的项目。仅在版本标签通过检查后自动发布附件。

本次未更改 Python 检索和意图识别算法。交互页是词法检索和证据摘录，不能代表向量召回、模型回答质量或真实市场统计。

[使用说明](https://github.com/mxr091/rag-project/tree/v0.3.0-preview.2#readme) · [工作流](https://github.com/mxr091/rag-project/actions/workflows/quality.yml)
