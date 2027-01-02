import { tx } from '../i18n/core.ts'
import { muonPrecisionKeys } from './conditional.ts'
import { mayPlanBF16 } from './acceleration.ts'
import { before, modelChain, branchCatalog, selection } from './graph.ts'
import { effective, type Specs } from './modules.ts'
import type { Block, Workflow } from './types.ts'

// Evaluate on the receiving task. A shared policy can be valid for one branch
// while another uses deterministic compute or a different model.
export function operatorIssues(
  w: Workflow,
  task: Block,
  specs: Specs,
  fields = branchCatalog(w, task).fields,
) {
  const issues: { host: Block; field: string; message: string }[] = []
  if (task.kind !== 'train') return issues
  const runtime = before(w, task.id, 'runtime')
  const optimizer = before(w, task.id, 'optimizer')
  const r = runtime ? effective(w, runtime, specs) : {}
  const mode = r['runtime.compute_mode']
  // Only preflight knows the GPU. Never infer an INT8 conversion from the strategy.
  const planned = runtime && mayPlanBF16(w, runtime, r)
  const fast =
    (planned || ['fast_int8', 'fast_bf16'].includes(String(mode))) && r['runtime.kernel_mode'] !== 'legacy'
  if (runtime) {
    const issue = (field: string, message: string) =>
      issues.push({ host: runtime, field: 'runtime.' + field, message })
    if (r['runtime.int8_gemm'] === 'fused' && (!fast || mode !== 'fast_int8'))
      issue('int8_gemm', tx('矩阵优先融合需要 INT8 加速和启用融合算子，可先恢复自动'))
    if (!fast || (!planned && mode !== 'fast_bf16') || r['runtime.device'] === 'cpu') {
      if (r['runtime.fp8_gemm'] && r['runtime.fp8_gemm'] !== 'off')
        issue('fp8_gemm', tx('FP8 矩阵乘法需要 CUDA、BF16 加速和融合算子，可关闭该选项'))
      if (r['runtime.grouped_gemm'] && r['runtime.grouped_gemm'] !== 'off')
        issue('grouped_gemm', tx('分组 INT8 矩阵乘法需要 CUDA、BF16 加速和融合算子，可关闭该选项'))
      if (r['runtime.nvfp4_forward'])
        issue('nvfp4_forward', tx('NVFP4 补偿前向需要 CUDA、BF16 加速和融合算子，可关闭该选项'))
    }
    if (r['runtime.nvfp4_backward']) {
      const [base] = selection(w, task)
      if (!base.startsWith('moss_image_') || !fast || mode !== 'fast_int8' || r['runtime.device'] === 'cpu')
        issue('nvfp4_backward', tx('NVFP4 反向需要 MOSS、CUDA、INT8 加速和融合算子，可关闭该选项'))
    }
    if (
      r['runtime.moss_input_fusion'] ||
      r['runtime.moss_int8_split'] ||
      (r['runtime.lora_down'] && r['runtime.lora_down'] !== 'legacy')
    ) {
      const [base, method] = selection(w, task)
      const adapter = modelChain(w, task.id).adapter
      const a = adapter ? effective(w, adapter, specs) : {}
      const supported =
        base.startsWith('moss_image_') && fast && mode === 'fast_int8' && r['runtime.device'] !== 'cpu'
      if (
        r['runtime.moss_int8_split'] &&
        (!supported || base !== 'moss_image_base' || method !== 'lora' || a['lora.dora'])
      )
        issue(
          'moss_int8_split',
          tx(
            '高值通道分离需要 MOSS-Image Base、LoRA（不含 DoRA）、CUDA 和 INT8 融合。要保留当前组合，请关闭高值通道分离。',
          ),
        )
      if (
        r['runtime.moss_input_fusion'] &&
        (!supported || r['runtime.kernel_mode'] !== 'experimental' || a['lora.mod_rank'])
      )
        issue('moss_input_fusion', tx('MOSS 输入融合需要 INT8 加速和实验融合，请关闭共享调制层训练'))
      if (
        r['runtime.moss_input_fusion'] &&
        (r['runtime.moss_fp32_residual'] || r['runtime.moss_residual_rotation'])
      )
        issue('moss_input_fusion', tx('MOSS 输入融合与 FP32 残差或在线残差旋转互斥，请关闭输入融合'))
      if (r['runtime.lora_down'] && r['runtime.lora_down'] !== 'legacy') {
        if (
          !supported ||
          method !== 'lora' ||
          r['runtime.lora_forward'] === 'legacy' ||
          r['training.adapter_precision'] === 'fp32'
        )
          issue('lora_down', tx('下投影加速需要 MOSS LoRA、INT8 加速、上投影融合及自动或 BF16 适配器精度'))
        else if (a['lora.dropout'] || a['lora.rank_dropout'] || a['lora.module_dropout'])
          issue('lora_down', tx('下投影加速需要将 LoRA 的所有 Dropout 设为 0'))
      }
    }
    const extra = [
      'moss_frozen_ffn',
      'moss_gate_gradient',
      'moss_residual_fusion',
      'moss_cache_policy',
      'moss_tile_order',
      'moss_lokr_backward',
      'moss_single_attention',
    ]
    for (const name of extra) {
      const value = r['runtime.' + name]
      if (!value || value === 'legacy') continue
      const [base, method] = selection(w, task)
      const matrix = !['moss_lokr_backward', 'moss_single_attention'].includes(name)
      if (
        !base.startsWith('moss_image_') ||
        !fast ||
        r['runtime.device'] === 'cpu' ||
        r['training.precision'] === 'fp32'
      )
        issue(name, tx('此算子需要 MOSS、CUDA 加速、BF16 训练和融合算子'))
      else if (matrix && (mode !== 'fast_int8' || r['runtime.int8_gemm'] === 'legacy'))
        issue(name, tx('请开启 INT8 加速和 INT8 矩阵融合'))
      else if (
        matrix &&
        name !== 'moss_tile_order' &&
        (r['runtime.moss_fp32_residual'] || r['runtime.moss_residual_rotation'] || r['runtime.low_vram'])
      )
        issue(name, tx('请关闭极低显存模式、FP32 残差和残差旋转'))
      else if (
        ['moss_gate_gradient', 'moss_cache_policy'].includes(name) &&
        (!['lora', 'lokr'].includes(method) ||
          r['training.adapter_precision'] === 'fp32' ||
          r[method === 'lora' ? 'runtime.lora_forward' : 'runtime.lokr_projection'] === 'legacy')
      )
        issue(name, tx('请使用 LoRA 或 LoKr，开启对应的投影融合，并将适配器精度设为自动或 BF16'))
      else if (name === 'moss_gate_gradient' && r['runtime.nvfp4_backward'])
        issue(name, tx('门控梯度编码与 NVFP4 反向不能同时开启'))
      else if (name === 'moss_lokr_backward' && (method !== 'lokr' || r['runtime.lokr_mix'] === 'legacy'))
        issue(name, tx('请使用 LoKr 并开启因子混合'))
      else if (
        name === 'moss_single_attention' &&
        !['auto', 'efficient'].includes(String(r['runtime.attention_backend'] ?? 'auto'))
      )
        issue(name, tx('单图注意力反向需要自动或高效注意力后端'))
      else if (
        name === 'moss_cache_policy' &&
        (r['training.gradient_checkpointing'] === false ||
          r['runtime.ffn_gate_cache'] === false ||
          r['runtime.activation_cache_mib'] === 0 ||
          r['runtime.activation_offload'])
      )
        issue(name, tx('投影缓存需要开启梯度重算和门控缓存，关闭激活卸载并保留缓存空间'))
    }
    if (r['runtime.async_activation_offload'] || r['runtime.moss_flash_varlen']) {
      const supported =
        selection(w, task)[0].startsWith('moss_image_') && fast && r['runtime.device'] !== 'cpu'
      if (
        r['runtime.async_activation_offload'] &&
        (!supported ||
          (!r['runtime.activation_offload'] && !r['runtime.low_vram'] && runtime.acceleration !== 'memory'))
      )
        issue('async_activation_offload', tx('异步激活卸载需要 MOSS、CUDA 加速、融合算子和激活卸载'))
      if (
        r['runtime.moss_flash_varlen'] &&
        (!supported ||
          r['training.precision'] === 'fp32' ||
          !['auto', 'flash'].includes(String(r['runtime.attention_backend'] ?? 'auto')))
      )
        issue('moss_flash_varlen', tx('Flash 变长注意力需要 MOSS、CUDA 加速、BF16 以及自动或 Flash 注意力'))
    }
    if (r['runtime.attention_backend'] && r['runtime.attention_backend'] !== 'auto' && !fast)
      issue('attention_backend', tx('指定注意力优先级需要加速和启用融合算子，可先恢复自动'))
    if (r['runtime.weight_prefetch'] === 'overlap' && !fast)
      issue('weight_prefetch', tx('优先重叠需要加速和启用融合算子，可先恢复自动'))
    if (Number(r['runtime.ffn_chunk_rows']) > 0) {
      const [base, method] = selection(w, task)
      const adapter = modelChain(w, task.id).adapter
      const a = adapter ? effective(w, adapter, specs) : {}
      if (!base.startsWith('moss_image_') || method !== 'lora')
        issue('ffn_chunk_rows', tx('手动前馈分块仅适用于 MOSS LoRA，改为 -1 可自动选择'))
      else if (!fast || r['training.gradient_checkpointing'] === false)
        issue('ffn_chunk_rows', tx('手动前馈分块需要加速、启用融合算子和梯度重算'))
      else if (
        a['lora.dropout'] ||
        a['lora.rank_dropout'] ||
        a['lora.module_dropout'] ||
        a['lora.mod_rank']
      )
        issue('ffn_chunk_rows', tx('手动前馈分块需要将 LoRA 的所有 dropout 和 mod_rank 设为 0'))
    }
  }
  if (optimizer) {
    const t = effective(w, optimizer, specs)
    const muon = (t['training.optimizer'] ?? fields['training.optimizer']?.default) === 'muon'
    const changed = t['training.muon_update'] && t['training.muon_update'] !== 'auto'
    const precision = muonPrecisionKeys.find((k) => k in t && t[k] !== fields[k]?.default)
    if (
      (t['training.optimizer'] ?? fields['training.optimizer']?.default) !== 'adamw' &&
      t['training.adamw_update'] === 'legacy'
    )
      issues.push({
        host: optimizer,
        field: 'training.adamw_update',
        message: tx('当前优化器未使用普通 AdamW，请恢复 AdamW 融合更新默认值或断开组件'),
      })
    else if (!muon && (changed || t['training.muon_batch'] === false || precision))
      issues.push({
        host: optimizer,
        field: changed ? 'training.muon_update' : (precision ?? 'training.muon_batch'),
        message: tx('当前优化器未使用 Muon，请恢复 Muon 更新默认值或断开组件'),
      })
    else if (t['training.muon_update'] === 'fused' && (!fast || t['training.muon_batch'] === false))
      issues.push({
        host: optimizer,
        field: 'training.muon_update',
        message: tx('Muon 优先融合需要加速、启用融合算子和同形矩阵分组'),
      })
  }
  return issues
}
