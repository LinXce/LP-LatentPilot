# 第三方组件与来源

## OpenMOSS

[Base 固定版本](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/tree/85975793d8b3d432f1b6e27f352abaa4c2a4c0d3) 和 [SFT 固定版本](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT/tree/f972bd4b4b9e3852133cc5da954d87bc32cd8fb9) 由 OpenMOSS-Team 提供。参见项目内的 [Apache License 2.0](licenses/MOSS-Image-Apache-2.0.txt)。

- `src/lp_trainer/models/moss.py` 与 `sampling.py` 的张量布局、模型计算和采样时间网格参考发行包中的 `pipeline_moss_image.py`。本项目使用原生 PyTorch 实现分桶训练、逐块重算、LoRA、可跳层的预览推理与采样隔离。
- `models/profiles/*.json` 是上述版本共用的三个架构配置文件，取自 Base 的 `transformer/config.json`、`text_encoder/config.json` 和 `vae/config.json`，按组件改名，保留原始内容。`models/catalog.json` 记录来自官方仓库的版本、文件名、字节数及内容摘要。引擎包不含模型权重和分词器词表。
- 缺件补齐只获取清单中的运行资源。用户仍需遵守所选权重、分词器和数据的使用条款。

## 初始化与更新策略

对照 [Anima LoRA 固定版本的 MOSS 参数](https://github.com/sorryhyun/anima_lora/blob/e99db8903dcafa8b45dcb0c765b40b1cf66f2d62/library/moss/requests.py)和[初始化约定](https://github.com/sorryhyun/anima_lora/blob/e99db8903dcafa8b45dcb0c765b40b1cf66f2d62/library/lines/adapters.py)，使用 PyTorch 的矩阵运算实现 SVD 切片、输入均值投影和高激活列排除。自动校准在用户本机进行，使用 LP 自己的样本选择和固定噪声分层，不分发上游的校准数据。Muon 逐矩阵模式调用 PyTorch，按形状分组的实现采用相同的动量、正交化系数和更新缩放，限制单组矩阵总元素数，以控制临时内存。

## 依赖与行为对照

- PyTorch 提供张量、自动微分、SDPA、梯度重算和 AdamW。Transformers 提供 Qwen3.5 文本模型和 Qwen2 分词器。Diffusers 提供 AutoencoderKLFlux2。Pillow、NumPy 和 Safetensors 用于图像处理和张量存储。实测版本见[Windows 依赖清单](requirements-win-cu130.txt)。
- Anima LoRA 提供了时间采样、阶段缓存、标签顺序和 EMA 窗口的行为对照。KohakuMossTrainer 用于核对离散时间分布、损失加权、ComfyUI 量化元数据及 ConvRot 数学约定。参考提交列于[范围文档](docs/01-项目范围.md)。项目独立实现训练路径，运行时不导入这些训练器。
- 已验证 ComfyUI 0.45.0 的 MOSS 权重映射及本地 Qwen3.5 词表。引擎只识别用户机器上的数据文件。`tools/verify_comfy.py` 是需显式指定可信 ComfyUI 安装的独立兼容性测试。

## 可选本机服务

FastAPI 和 Starlette 负责本机 HTTP 路由与事件流。Uvicorn 提供 ASGI 服务，Tomli-W 用于原生配置导出。依赖版本见[服务依赖清单](requirements-service-win-cu130.txt)。本地交付包不打包这些库，不附带前端框架或浏览器。
