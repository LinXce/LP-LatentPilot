# 第三方组件与来源

项目原创代码和文档采用 [MIT 许可](licenses/LP-LatentPilot-MIT.txt)。下列依赖、第三方实现、模型及权重各自的授权条件继续适用。

## 中文资源排序

[拼音分组表](src/lp_service/pinyin.json)由[本地生成脚本](tools/export_pinyin.mjs)按 Node.js 24.19.0 的 Intl.Collator 拼音顺序生成，使用 ICU 78.3、Unicode 17.0。随包附带 [Unicode 许可声明](licenses/Unicode-3.0.txt)。服务运行时直接读取分组表，无需 Node.js 或联网。

## OpenMOSS

[Base 固定版本](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/tree/85975793d8b3d432f1b6e27f352abaa4c2a4c0d3) 和 [SFT 固定版本](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT/tree/f972bd4b4b9e3852133cc5da954d87bc32cd8fb9) 由 OpenMOSS-Team 提供。参见项目内的 [Apache License 2.0](licenses/MOSS-Image-Apache-2.0.txt)。

- `src/lp_trainer/models/moss.py` 与 `sampling.py` 的张量布局、模型计算和采样时间网格参考发行包中的 `pipeline_moss_image.py`。本项目使用原生 PyTorch 实现分桶训练、逐块重算、LoRA、可跳层的预览推理与采样隔离。
- `models/profiles/*.json` 是上述版本共用的三个架构配置文件，取自 Base 的 `transformer/config.json`、`text_encoder/config.json` 和 `vae/config.json`，按组件改名，保留原始内容。`models/catalog.json` 记录来自官方仓库的版本、文件名、字节数及内容摘要。引擎包不含模型权重和分词器词表。
- 缺件补齐只获取清单中的运行资源。用户仍需遵守所选权重、分词器和数据的使用条款。

## Anima 与 Krea 2

- [Anima 模型卡](https://huggingface.co/circlestone-labs/Anima)和[模型许可](https://huggingface.co/circlestone-labs/Anima/blob/main/LICENSE.md)说明权重与衍生物的使用和分发条件。LoRA 也在衍生物范围内。请在参赛展示、提供权重或商业使用前核对原文。双分词器与图像编解码器来源见 [Anima 训练指南](docs/17-Anima.md)。
- [Krea 2 官方实现](https://github.com/krea-ai/krea-2)与 [RAW 模型权重](https://huggingface.co/krea/Krea-2-Raw)的许可分开。LP 使用本机 Diffusers 的网络定义，训练前核对文件与目标层。语言模型、VAE 与量化布局来源见 [Krea 2 训练指南](docs/18-Krea2.md)。
- 冻结层卸载对照 [Musubi Tuner 的块交换](https://github.com/kohya-ss/musubi-tuner/blob/main/docs/block_swap.md)和 [AI Toolkit 的分层卸载](https://github.com/ostris/ai-toolkit/blob/main/ui/src/docs.tsx)。LP 按可用显存和主存预算选择常驻、锁页或双缓冲传输。验证使用本地模型与 ComfyUI，源码与本地版本快照不含第三方权重。

## LoHa 与 BOFT

- LoHa 的矩阵分解参考 [LyCORIS 论文](https://arxiv.org/abs/2309.14859)。初始化参数对照 [LyCORIS 主分支的线性 LoHa](https://github.com/KohakuBlueleaf/LyCORIS/blob/main/lycoris/modules/loha.py)，参照版本为 2026-12-31 查阅的 main 分支，适用 [Apache-2.0](https://github.com/KohakuBlueleaf/LyCORIS/blob/main/LICENSE.md)。
- BOFT 依据[正交蝶形分解论文](https://arxiv.org/abs/2311.06243)实现。权重命名、旋转顺序与缩放按本机 ComfyUI 0.45.0 的 [LoHa](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/weight_adapter/loha.py) 与 [BOFT](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/weight_adapter/boft.py) 加载器进行互操作验证。ComfyUI 采用 [GPL-3.0](https://github.com/Comfy-Org/ComfyUI/blob/master/LICENSE)。
- LP 自行实现线性训练分支、反向分块、离线采样和权重读写。上述仓库用于核对与本机测试，运行时无需安装，套件未引入其源码或权重。

## 初始化与更新策略

对照 [Anima LoRA 固定版本的 MOSS 参数](https://github.com/sorryhyun/anima_lora/blob/e99db8903dcafa8b45dcb0c765b40b1cf66f2d62/library/moss/requests.py)和[初始化约定](https://github.com/sorryhyun/anima_lora/blob/e99db8903dcafa8b45dcb0c765b40b1cf66f2d62/library/lines/adapters.py)，使用 PyTorch 的矩阵运算实现 SVD 切片、输入均值投影和高激活列排除。自动校准在用户本机进行，使用 LP 自己的样本选择和固定噪声分层，不分发上游的校准数据。Muon 逐矩阵模式调用 PyTorch，按形状分组的实现采用相同的动量、正交化系数和更新缩放，限制单组矩阵总元素数，以控制临时内存。

- AdamW8bit 和 Lion8bit 通过 [bitsandbytes](https://huggingface.co/docs/bitsandbytes/optimizers) 的 0.51.0 版运行。发行包按 [MIT 许可](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/LICENSE) 单独安装。LP 按其块大小和最小张量阈值保存状态，固定查表由运行库重建。
- Adafactor 使用已安装的 [Transformers 优化器](https://huggingface.co/docs/transformers/main_classes/optimizer_schedules)，关闭内部相对步长和参数缩放，使用 LP 的学习率曲线。
- Prodigy 参考 [Mishchenko 与 Defazio 的算法](https://arxiv.org/abs/2306.06101)和[作者参考实现](https://github.com/konstmish/prodigy)。LP 用 PyTorch 实现单设备全局步长估计、LoRA 投影分组与分页更新。只在数值对照中使用 `prodigyopt 1.1.2`，运行时不依赖该包。

## 可选 CUDA 训练算子

- [KohakuMossTrainer 的量化设计](https://github.com/KohakuBlueleaf/KohakuMossTrainer/blob/main/docs/internals/quant-kernels.md)和[开发说明](https://github.com/KohakuBlueleaf/KohakuMossTrainer/blob/main/docs/internals/kernel-dev.md)用于研究旋转与量化融合、按形状选择执行路径和性能对照。LP 自行实现 NVRTC 源码、分派、梯度与测试，未引入上游内核包。
- BF16 矩阵乘加的寄存器布局依据 [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)。Q/K 融合的归约顺序和舍入边界对照 [PyTorch 2.13 的 RMSNorm 实现](https://github.com/pytorch/pytorch/blob/v2.13.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu)。本项目只分发自己的实现，并在本机对照 PyTorch 运算。

## 依赖与行为对照

- PyTorch 提供张量、自动微分、SDPA、梯度重算和 AdamW。Transformers 提供 Qwen3.5 文本模型和 Qwen2 分词器。Diffusers 提供 AutoencoderKLFlux2。Pillow、NumPy 和 Safetensors 用于图像处理和张量存储。实测版本见[Windows 依赖清单](requirements-win-cu130.txt)。
- Anima LoRA 提供了时间采样、阶段缓存、标签顺序和 EMA 窗口的行为对照。KohakuMossTrainer 用于核对离散时间分布、损失加权、ComfyUI 量化元数据及 ConvRot 数学约定。参考版本分别为 `e99db8903dca` 和 `78416a26f947`。项目独立实现训练路径，运行时不导入这些训练器。
- 训练循环和网络注入参考 sd-scripts（`8c088eba9cd5`），缓存和阶段划分参考 Musubi Tuner（`f8a1b03794a4`）。
- 已验证 ComfyUI 0.45.0 的 MOSS 权重映射及本地 Qwen3.5 词表。引擎只识别用户机器上的数据文件。`tools/verify_comfy.py` 是需显式指定可信 ComfyUI 安装的独立兼容性测试。

## 可选训练算子与方法参考

- [FlashAttention](https://github.com/Dao-AILab/flash-attention) 为可选依赖。优先探测 PyTorch 变长接口，其次使用已装的 flash-attn。Windows SM 12.0 可选本机构建脚本仅在用户明确运行时，使用 [PyPI 2.8.3 源码包](https://pypi.org/project/flash-attn/2.8.3/) 编译 BF16、头宽 128 的非因果训练内核，随本地模块保留 BSD 3-Clause 许可。仓库不包含第三方源码、编译产物或自动下载器。
- [QLoRA 论文](https://arxiv.org/abs/2305.14314) 提供 NF4 原理。本项目用正态分位点生成码表，在内存中保留每 64 个值的 FP32 比例，不依赖外部 NF4 文件格式。
- [MOSS Image LoRA Trainer](https://github.com/cnmlgbdrnm-prog/moss-image-lora-trainer/tree/a4c289ea731f4ae5919eddcf4e0d7efe83d49dc0) 用于了解训练方法和性能取舍。异步检查点、噪声统计、采样调度、多长度文本、NF4 及旋转路径均在本项目独立实现，未引入该仓库文件或运行时依赖。

## 可选本机服务

FastAPI 和 Starlette 负责本机 HTTP 路由与事件流。Uvicorn 提供 ASGI 服务，Tomli-W 用于原生配置导出。依赖版本见[服务依赖清单](requirements-service-win-cu130.txt)。本地交付包不打包这些库，不附带前端框架或浏览器。
