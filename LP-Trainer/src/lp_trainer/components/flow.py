"""Common flow-matching fields and session methods. Static catalogs never import torch."""

from time import perf_counter

from ..kernels.settings import RUNTIME_FIELDS
from ..models.projection_storage import STORAGE_MODES
from ..optimizer_spec import OPTIMIZERS
from .adapters import PROJECTION_METHODS
from .base import Field, Requirement, Support
from .cache_speed import DEFAULT_POLICY, POLICIES

FAST_MODES = ("fast_bf16", "fast_int8")


def flow_fields(depth):
    return {
        "training.timestep": Field("logit_normal", "流匹配时间采样方式", ("logit_normal", "uniform")),
        "training.sigma_mu": Field(0., "logit-normal 采样的正态均值", (), -10, 10),
        "training.sigma_std": Field(1., "正态标准差", (), 0.01, 10),
        "training.full_noise_prob": Field(0.0, "直接训练纯噪声端点的概率", (), 0, 1),
        "training.time_shift": Field(1.0, "训练 sigma 偏移，1 保持原始分布", (), 0.01, 100),
        "training.loss": Field("mse", "速度预测损失", ("mse", "mae", "huber")),
        "training.huber_delta": Field(1.0, "Huber 损失转折点", (), 1e-6, 1000),
        "training.weighting": Field("none", "按速度、干净样本或噪声空间加权", ("none", "x0", "eps")),
        "runtime.text_reserve_gib": Field(3.0, "文本编码为激活与换入层保留的显存", (), 1, 128),
        "runtime.compute_mode": Field(
            "deterministic",
            "默认沿用确定性训练。BF16 加速优先使用融合算子和高效注意力。实验性 INT8 加速还会"
            "逐行量化冻结投影的输入和反向梯度，需要 INT8 底模或 INT8 存储。加速模式仅用于 CUDA "
            "和 BF16，结果可能有数值差异。完整续训须使用原模式。",
            ("deterministic", *FAST_MODES),
        ),
        "runtime.kernel_mode": Field(
            "auto",
            "仅加速模式生效。自动按底模启用 Q/K 归一化与旋转融合、INT8 向量反量化和 LoRA 上投影融合。"
            "MOSS LoKr 在实际分解因子为 8 或 16 时尝试加速因子混合，INT8 加速还可合并残差。"
            "可在底模加载时分块融合量化 FP16/BF16 主干，保留已有编码。"
            "兼容的 W4A8、W6A8 文本编码器和主干自动尝试融合解码，保留原有分组与舍入精度。"
            "MOSS 同长度短文本足够多时核对 CUDA 图重放，只有输出一致且预计能加速才复用。"
            "INT8 加速可并行量化逐通道梯度。MOSS LoRA 和 LoKr 可按缓存预算减少前馈层重算。"
            "256 通道 ConvRot 默认先核对本机 Tensor Core 结果。原有算子保留旧版计算路径。"
            "实验融合对 ConvRot 改用蝶形变换，改变浮点求和顺序，"
            "可能影响训练轨迹。完整续训沿用原策略。",
            ("auto", "legacy", "experimental"),
        ),
        **RUNTIME_FIELDS,
        "runtime.low_vram": Field(
            False, "极低显存模式。CUDA 上逐层换入冻结权重和文本编码器，开启激活卸载、VAE 分块，关闭额外激活缓存"
            "和整层预取，梯度与优化器状态暂存到内存。SVD 初始化与自动解码用 CPU。"
            "需要梯度重算，增加内存与传输开销。"
            "不降低分辨率、批量、训练层数或精度。",
        ),
        "runtime.offload_blocks": Field(0, "由 CPU 保存、训练时按需换入的冻结 DiT 块数。自动卸载开启时为下限，0 允许引擎自行选择。", (), 0, depth),
        "runtime.base_storage": Field(
            "native", "仅加载时转换浮点主干投影，保留已编码的权重，不修改文件。原生跟随模型计算精度，"
            "FP16 和 BF16 只指定存储精度。INT8 和 FP8 E4M3 按行缩放。NVFP4 每 16 个数共享比例，可进一步节省显存，"
            "NF4 每 64 个数共享 FP32 比例，可节省权重显存，加载和解码需要额外时间。量化会引入误差。"
            "使用 BF16 加速即可，不要求原生四位算力。", STORAGE_MODES),
        "runtime.activation_cache_mib": Field(
            -1, "加速训练的额外激活缓存预算，单位 MiB。-1 按可用显存自动选择，0 关闭，正数限制计划用量。"
                "梯度重算选自动或开启且未卸载激活时生效，不包含必需的块输入、优化器和临时工作区。", minimum=-1),
        "runtime.auto_checkpoint": Field(False,
            "自动选择梯度重算。加速训练按最大微批、训练层范围、显存预算和可用量评估能否免重算。"
            "放不下时保留检查点，优先复用部分中间结果。显存优先、激活卸载和 FFN 分块保留重算。"
            "画布中与梯度重算合为一个选项。"),
        "runtime.adaptive_cache": Field(False,
            "CUDA 加速训练按下一批图文长度和显存余量调整梯度检查点的重算范围，优先保留放得下的注意力结果。"
            "配合自动卸载按最大微批规划块数，必要时再移出独立的量化冻结投影。梯度重算需选自动或开启，并关闭激活卸载。"
            "连续三次余量充足才逐级恢复。不改变批量和精度，无法保证不超显存。"),
        "runtime.adaptive_cache_policy": Field(DEFAULT_POLICY,
            "自适应显存调度开启且存在可估算的缩减档时，按同类微批的图片吞吐量选择缓存档位。"
            "均衡允许慢 2%，速度优先要求至少快 3%，显存优先允许慢 10% 并可尝试单图微批。"
            "速度优先已自动免重算时跳过缩减档测速。"
            "样本不足不作测速决定，显存压力保护始终优先。", tuple(POLICIES)),
        "runtime.activation_offload": Field(False, "将梯度重算需要的块输入保留在 CPU"),
        "runtime.auto_offload": Field(False,
            "保留手动卸载下限。配合自动梯度重算、自适应显存调度和权重预取，按显存和主存余量选择驻留或流水换入。"
            "均衡模式可尝试全流水。显存紧张时，可在更新之间移出部分量化冻结投影。"),
        "runtime.reuse_base": Field(True, "队列相邻任务底模和精度一致时，在内存暂存冻结权重，减少重复读取和量化。"
                                        "每次训练独立初始化。极低显存模式、完整续训或可用内存不足时跳过。"),
        "runtime.vram_budget_gib": Field(
            0.0, "CUDA 显存规划预算（GiB）。0 跟随实际可用量。正值限制文本层驻留、预取和可选缓存，"
            "开启自动卸载时也用于分配训练层。极低显存模式和 CPU 忽略此项。不会限制进程或保证峰值。", (), 0, 128),
        "runtime.train_reserve_gib": Field(4.5, "自动卸载时为激活、优化器和临时权重预留显存", (), 1, 128),
        "runtime.vae_tiling": Field(False, "大图分块编码与解码，降低 VAE 峰值显存"),
        "sample.steps": Field(50, "Euler 去噪步数", (), 1, 200),
        "sample.guidance": Field(3.0, "CFG 引导系数，1 关闭负向分支", (), 1, 30),
        "sample.shift": Field(5.0, "采样时间偏移", (), 0.1, 50),
        "sample.decode_device": Field("auto", "解码设备，auto 在极低显存模式时使用 CPU，其余情况下显存不足时回退 CPU",
                                      ("auto", "cpu", "cuda")),
    }


_FAST_REQUIREMENTS = tuple(
    Requirement("runtime.compute_mode", mode, key, value, message)
    for mode in FAST_MODES
    for key, value, message in (
        ("runtime.device", "cuda", "训练加速需要 CUDA 设备"),
        ("training.precision", "bf16", "训练加速需要 BF16 训练精度"),
    )
)


def flow_support():
    return tuple(Support(
        method, optimizers=OPTIMIZERS, storage=STORAGE_MODES, objective="flow_matching", sampler="euler",
        requirements=(
            *_FAST_REQUIREMENTS,
            Requirement("runtime.low_vram", True, "runtime.device", "cuda",
                        "极低显存模式需要 CUDA 设备，使用 CPU 时请关闭极低显存模式"),
            Requirement("runtime.low_vram", True, "training.gradient_checkpointing", True,
                        "极低显存模式需要开启梯度重算"),
            Requirement("sample.decode_device", "cuda", "runtime.device", "cuda",
                        "CPU 训练需要使用 CPU 或自动解码"),
            Requirement("runtime.activation_offload", True, "training.gradient_checkpointing", True,
                        "activation_offload 需要开启梯度重算"),
            Requirement("runtime.auto_checkpoint", True, "training.gradient_checkpointing", True,
                        "自动判断与手动关闭梯度重算不能同时启用，请只选择一种方式"),
        ),
        memory_fields=("training.gradient_checkpointing", "runtime.auto_checkpoint", "runtime.low_vram", "runtime.offload_blocks",
                       "runtime.activation_offload", "runtime.activation_cache_mib", "runtime.adaptive_cache",
                       "runtime.adaptive_cache_policy",
                       "runtime.auto_offload", "runtime.reuse_base", "runtime.vram_budget_gib", "runtime.vae_tiling",
                       "runtime.text_reserve_gib", "runtime.train_reserve_gib", "runtime.ram_cache_mib"),
    ) for method in PROJECTION_METHODS)

class FlowSession:
    """The architecture supplies its backbone, placement, encoders and preview schedule."""

    keep_caption_lengths = False
    slider = None
    preservation_layers = ()

    def pipeline_placement(self, plan, free, host, initial):
        """Refine the minimum placement on supported workers before the model is loaded."""
        if self.device.type != "cuda" or not host:
            return None
        import torch

        from .pipeline_plan import eligible

        run = self.run
        if torch.version.hip or not eligible(run.cfg, plan):
            return None
        return run.component.pipeline_placement(
            run.cfg, run.parts["transformer"], plan, free, host, initial)

    def track_prefetch(self, window, *, first=0):
        """Record what was actually installed, including staging fallbacks."""
        from ..kernels.profile import requested
        from ..kernels.registry import allows

        if window and allows(self.run.cfg, "weight_prefetch"):
            window.configure(first, profile=requested(self.run.cfg["runtime"]))
            self.prefetch_window = window
        self.transfer_report = dict(
            initial_blocks=getattr(self, "initial_offload", self.offloaded),
            selected_blocks=self.offloaded,
            prefetched_blocks=self.offloaded if window else 0,
            staging=bool(window and window.staging),
        )
        return self.transfer_report["staging"]

    def load_transformer(self, loader, dtype, offloaded):
        """Share storage dispatch, fallback and one-time reporting across backbones."""
        runtime = self.run.cfg["runtime"]
        fast = runtime.get("compute_mode") in FAST_MODES
        storage = runtime["base_storage"]
        encoder = None
        if (fast and self.device.type == "cuda" and runtime.get("kernel_mode", "auto") != "legacy"
                and storage in ("int8", "fp8", "nvfp4")):
            from ..models.load_compression import LoadEncoder

            encoder = LoadEncoder(self.device, storage)
        part = self.run.parts["transformer"]
        started = perf_counter()
        model = loader(part, self.device, dtype, offloaded, storage,
                       accelerate_compression=fast, low_vram=runtime.get("low_vram", False), encoder=encoder)
        load_seconds = perf_counter() - started
        from ..kernels.registry import allows, has_nvfp4

        from ..models.grouped import BITS

        if fast and any(q.get("format") in BITS for q in (part.get("quantization") or {}).values()):
            from ..models.w4_decode import enable

            enable(model, self.device, runtime, self.run.emit, scope="transformer")
        if runtime.get("compute_mode") == "fast_bf16" and (
                storage == "int8" or any(q.get("format") == "int8_tensorwise"
                                         for q in (part.get("quantization") or {}).values())):
            from ..models import int8_weight

            int8_weight.enable(model, self.device, runtime, self.run.emit, scope="transformer")
        if (runtime.get("compute_mode") == "fast_bf16" and self.device.type == "cuda"
                and has_nvfp4(part, runtime)):
            from ..kernels.stats import Usage
            from ..models.nvfp4_storage import enable_fast_decode

            usage = Usage()
            if enable_fast_decode(model, self.device, self.run.emit, usage=usage):
                self.nvfp4_usage = usage
        if storage == "nf4" and allows(self.run.cfg, "nf4_decode"):
            from ..kernels.stats import Usage
            from ..models.nf4_decode import enable

            usage = Usage()
            if enable(model, self.device, self.run.emit, usage):
                self.nf4_usage = usage
        if encoder is not None:
            encoder.report(self.run.emit, load_seconds=load_seconds)
        return model

    def warn_memory(self, free, need):
        if free is None or need <= free:
            return
        if self.run.cfg["runtime"].get("low_vram"):
            hint = "已启用极低显存模式，全部冻结块均按需换入。可减小单次批量或分辨率，或将 EMA 放在 CPU。"
        else:
            hint = "可在训练加速中开启极低显存模式，或减小单次批量。"
        budgeted = self.run.resources.get("budget_device_bytes")
        limit = "规划预算或实际可用量" if budgeted else "可用量"
        self.run.emit("warning", message=f"预计训练显存需求超过{limit}。" + hint + "仍按当前配置继续。")

    def enable_training(self, *, preserve_rng):
        runtime = self.run.cfg["runtime"]
        if self.device.type == "cuda" and runtime.get("compute_mode", "deterministic") != "deterministic":
            from ..kernels.registry import allows
            from ..kernels.stats import Usage
            from ..models import fp8_decode, int8_kernels

            if allows(self.run.cfg, "fp8_decode"):
                usage = Usage()
                if fp8_decode.enable(self.model, self.device, self.run.emit, usage=usage):
                    self.fp8_usage = usage
            if allows(self.run.cfg, "fp8_gemm"):
                from ..kernels import fp8_gemm

                self.fp8_plan = fp8_gemm.enable(self.model, self.device, runtime["fp8_gemm"], self.run.emit)
            if allows(self.run.cfg, "grouped_gemm"):
                from ..kernels import grouped_gemm

                self.grouped_plan = grouped_gemm.enable(self.model, self.device, runtime["grouped_gemm"], self.run.emit)
            if allows(self.run.cfg, "nvfp4_forward"):
                from ..kernels import nvfp4_forward

                self.nvfp4_forward_plan = nvfp4_forward.enable(self.model, self.device, self.run.emit)
            policy = runtime.get("kernel_mode", "auto")
            if runtime.get("compute_mode") == "fast_int8" and policy != "legacy":
                # Turning off a vector epilogue must not disable gradient
                # quantization or the independent rotation path (and vice versa).
                self.rotation_plan = int8_kernels.enable(
                    self.model, self.device, self.run.emit, experimental=policy == "experimental",
                    vector=allows(self.run.cfg, "int8_decode"), convrot=allows(self.run.cfg, "convrot"))
                self.decode_usage = getattr(self.rotation_plan, "decode_usage", None)
            if allows(self.run.cfg, "int8_gemm"):
                from ..kernels import int8_gemm

                self.gemm_plan = int8_gemm.enable(self.model, self.device, runtime, self.run.emit)
        if runtime.get("low_vram") and self.device.type == "cuda":
            from ..models.paging import enable_direct

            self.model.pin_checkpoints = enable_direct(self.model, self.device, self.run.resources, self.run.emit)
            if (runtime.get("compute_mode") == "fast_int8" and runtime.get("weight_prefetch") != "off"
                    and runtime.get("kernel_mode") != "legacy"):
                from ..kernels.transfer import install

                self.projection_stream = install(self.model, self.device, self.run.resources, self.run.emit)
        self.model.preserve_rng = preserve_rng
        self.model.train()

    def loss(self, reader, indices, generator):
        from .. import objectives
        from ..data.batches import batch

        values = batch(reader, self.run.inputs, indices, self.device, generator,
                       self.run.cfg["data"]["caption_dropout"], keep_lengths=self.keep_caption_lengths)
        if self.preservation_layers:
            samples = self.run.inputs["samples"]
            preserve = [samples[i].get("regularization") == "preserve" for i in indices]
            if any(preserve):
                values["preservation"] = (self.preservation_layers, preserve)
        return objectives.flow_loss(self.model, **values, generator=generator,
                                    settings=self.run.cfg["training"])

    def validation_settings(self):
        cfg = self.run.cfg
        fields = ("timestep", "sigma_mu", "sigma_std", "sigma_cutoff", "uniform_mix", "full_noise_prob",
                  "time_shift", "loss", "huber_delta", "weighting", "precision")
        return {**{k: cfg["training"][k] for k in fields if k in cfg["training"]}, "base_storage": cfg["runtime"]["base_storage"],
                "compute_mode": cfg["runtime"].get("compute_mode", "deterministic"),
                "device": self.device.type, "fused": getattr(self, "fused", False)}

    def validation_loss(self, reader, index, generator):
        if self.slider is not None:
            return self.slider.validation_loss(reader, index, generator)
        from .. import objectives
        from ..data.batches import batch

        values = batch(reader, self.run.inputs, [index], self.device, generator, 0.)
        # Equal weight per unique image, preserving spatial masks and the configured objective.
        values["weights"] = None
        return objectives.flow_loss(self.model, **values, generator=generator,
                                    settings=self.run.cfg["training"])

    def calibration_forward(self, noisy_z, sigma, text):
        import torch

        return self.model(noisy_z, torch.tensor([sigma * 1000], device=noisy_z.device), text)
