"""Static LoRA options and checks. Only bind() imports the PyTorch implementation."""

from ...files import UserError
from ..base import Field
from .base import Adapter
from .weights import ProjectionExport, check_source


class LoRA(Adapter):
    def fields(self):
        return {
            "rank": Field(16, "目标投影的低秩维度", (), 1, 256),
            "alpha": Field(16.0, "LoRA 缩放分子，实际比例为 alpha / rank", (), 1e-6, 4096),
            "dropout": Field(0.0, "训练时 LoRA 分支的输入丢弃率", (), 0, 0.95),
        }

    def check_source(self, path, model):
        check_source(path, model, self)

    def check_layout(self, options, layout, weights):
        rank = options["rank"]
        if any(rank > min(shape) for shape in layout.values()):
            raise UserError("lora.rank 超过底模目标投影维度")
        if weights:
            self.projection_export(options, layout).check(weights)

    def projection_export(self, options, layout):
        rank = options["rank"]
        names = {"down": "lora_down.weight", "up": "lora_up.weight"}
        shapes = {name: {names["down"]: (rank, cols), names["up"]: (rows, rank)}
                  for name, (cols, rows) in layout.items()}
        return ProjectionExport(names, shapes, float(options["alpha"]))

    def parameter_count(self, options, layout):
        return options["rank"] * sum(cols + rows for cols, rows in layout.values())

    def bind(self, run, backbone, layout, device):
        from ...methods.lora import LoRABinding

        return LoRABinding(run, backbone, layout, device)


LORA = LoRA("lora", "LoRA")
