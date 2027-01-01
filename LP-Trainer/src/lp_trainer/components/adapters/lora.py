"""Static LoRA options and checks. Only bind() imports the PyTorch implementation."""

from ...files import UserError
from ...methods.init_options import INIT, check_basis, check_files, check_options
from ..base import Field
from ..rates import BLOCK_LR
from .base import DROPOUT_FIELDS, Adapter
from .weights import ProjectionExport, check_source


class LoRA(Adapter):
    def fields(self):
        return {
            **INIT,
            "groups": Field([], "有序训练分组，只训练所列投影，每个投影只能出现一次"),
            "block_ranks": Field([], "按层号从 0 开始排列的 Rank。1 至 256 为指定值，0 或省略沿用全局 Rank。分组手填的 Rank 优先，未选层不参与训练。"),
            "block_lr": BLOCK_LR,
            "dora": Field(False, "DoRA 按输出通道独立学习幅度，低秩分支学习方向。额外计算方向范数，不使用普通 LoRA 专用加法融合。"),
            "dora_lr_ratio": Field(1., "幅度相对下投影的学习率倍率，仅在启用 DoRA 时生效", (), 1e-6, 1000),
            "up_lr_ratio": Field(1., "LoRA+ 上投影与下投影的学习率之比，1 保持相同", (), 1e-6, 1000),
            "mod_rank": Field(0, "共享时间调制层的 LoRA 秩，0 不训练该层", (), 0, 256),
            "mod_alpha": Field(0., "调制层 Alpha，0 沿用主 Alpha 并按秩比的平方根调整", (), 0, 4096),
            "rank": Field(16, "目标投影的低秩维度", (), 1, 256),
            "alpha": Field(16.0, "LoRA 缩放分子，实际比例为 alpha / rank", (), 1e-6, 4096),
            **DROPOUT_FIELDS,
        }

    initialization_paths = ("channel_mean", "channel_stats")

    def validate_options(self, options, explicit):
        check_options(options)
        if not options.get("dora") and options.get("dora_lr_ratio", 1.) != 1.:
            raise UserError("lora.dora_lr_ratio 需要启用 DoRA")
        if options.get("mod_alpha") and not options.get("mod_rank"):
            raise UserError("lora.mod_alpha 仅可用于已启用的共享调制层")

    def check_source(self, path, model):
        check_source(path, model, self)

    def check_initialization(self, options, layout):
        policies = getattr(layout, "overrides", {})
        check_files(options, {n: dims for n, dims in layout.items()
                              if not policies.get(n, {}).get("modulation")})

    def check_layout(self, options, layout, weights):
        policies = getattr(layout, "overrides", {})
        for name, dims in layout.items():
            policy = policies.get(name, options)
            rank = policy["rank"]
            if rank > min(dims):
                raise UserError(f"lora.rank 超过底模目标投影维度 {name}")
            if not policy.get("modulation"):
                check_basis(options, name, dims, rank)
        if weights:
            self.projection_export(options, layout).check(weights)

    def projection_export(self, options, layout):
        policies = getattr(layout, "overrides", {})
        names = {"down": "lora_down.weight", "up": "lora_up.weight"}
        if options.get("dora"):
            names["magnitude"] = "dora_scale"
        shapes, alphas = {}, {}
        for name, (cols, rows) in layout.items():
            own = policies.get(name, options)
            rank = own["rank"]
            shapes[name] = {names["down"]: (rank, cols), names["up"]: (rows, rank)}
            if options.get("dora"):
                shapes[name]["dora_scale"] = (rows, 1)
            alphas[name] = float(own["alpha"])
        return ProjectionExport(names, shapes, alphas if policies else float(options["alpha"]),
                                getattr(layout, "export_names", None))

    def parameter_shapes(self, options, layout):
        policies = getattr(layout, "overrides", {})
        for name, (cols, rows) in layout.items():
            rank = policies.get(name, options)["rank"]
            yield rank, cols
            yield rows, rank
            if options.get("dora"):
                yield rows, 1

    def bind(self, run, backbone, layout, device):
        from ...methods.lora import LoRABinding

        return LoRABinding(run, backbone, layout, device)


LORA = LoRA("lora", "LoRA")
