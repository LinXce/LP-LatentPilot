# 08　MOSS 的 LoKr 训练

[使用示例](../examples/config.lokr.toml) · [选择算法](07-微调算法与保存点.md) · [开发和复查](../experiments/0.1.0开发与复查.md)

Base 和 SFT 共用这套 LoKr 实现。原有配置省略算法时仍选择 LoRA。切换到 LoKr 时，将算法字段放入 `[lokr]`，移除 `[lora]`，可以直接使用下面的选项。

```toml
[components]
base_model = "moss_image_sft"
adapter = "lokr"

[lokr]
factor = 8
rank = 16
alpha = 0
dropout = 0.0
targets = "all"
blocks = []
```

`targets` 和 `blocks` 与该底模的 LoRA 选层方式相同。`dropout` 只作用于训练中的微调分支。原生读取和导出的键使用 MOSS 模块路径。

| 选项 | 含义 |
| --- | --- |
| `factor` | 第一个方阵的边长，必须同时整除输入和输出维度。0 对每个投影从 8 到 2 依次寻找满足维度和秩的最大因子 |
| `rank > 0` | 第二个矩阵分解为两块，秩不得大于拆分后的输入和输出最小值。导出 `lokr_w1`、`lokr_w2_a`、`lokr_w2_b` 和 `alpha` |
| `rank = 0` | 直接训练完整的第二个矩阵。导出 `lokr_w1`、`lokr_w2` 和 `alpha`。此时请将配置中的 `alpha` 设为 0 |
| `alpha` | 0 表示缩放为 1。分解模式可填写正数，实际倍率为 `alpha / rank`。保存时写入相应的有效 alpha |

对输入宽度为 `n`、输出宽度为 `m` 的投影，令 `f` 为选中的因子。第一个矩阵大小是 `f × f`，第二个矩阵是 `(m/f) × (n/f)`。低秩模式每个投影训练 `f² + rank × (m+n)/f` 个参数，完整模式训练 `f² + mn/f²` 个参数。完整模式下使用太小的因子可能导致较高的显存和磁盘占用。

训练分别乘较小的因子矩阵，避免为每次前向创建 `m × n` 的完整增量。首步前增量为零。支持 AdamW、Lion、Muon、EMA、底模卸载、梯度重算和训练中预览。CPU 测试用显式 Kronecker 积作为参考，对照输出、输入梯度与所有可训练参数的梯度。

完整续训要求算法、选层及超参数一致。`resume.weights` 仅接受键名、形状、算法和缩放均匹配的导出。LoRA 与 LoKr 不能互相加载。外部工具生成的卷积分解、双侧分解、不同命名或缺少 alpha 的 LoKr 文件不在兼容范围内。
