import assert from 'node:assert/strict'
import test from 'node:test'
import contract from './contract-v1.json' with { type: 'json' }
import { operatorReport } from '../src/run/operatorEvents.ts'
import { cacheDiagnosis, diagnosis, executionDiagnosis } from '../src/run/diagnosis.ts'

test('the prefetch report distinguishes final residency and includes one-time copies', () => {
  const report = operatorReport({
    event: 'kernel_dispatch',
    seq: 1,
    time: 0,
    operators: {
      weight_prefetch: {
        initial_blocks: 0,
        selected_blocks: 42,
        prefetched_blocks: 42,
        staging: false,
        window_slots: 2,
        streaming_blocks: 30,
        retained_blocks: 12,
        copy_bytes: 1.5 * 2 ** 30,
        retained_copy_bytes: 2 ** 29,
      },
    },
  })!
  assert.match(report.lines[0], /结束时 2 槽 · 流水 30 块 · 额外驻留 12 块.*累计 1.50 GiB/)
})

test('NVFP4 weight decode is distinct from the optional four-bit input gradient', () => {
  const report = operatorReport({
    event: 'kernel_dispatch',
    seq: 1,
    time: 0,
    operators: {
      nvfp4_decode: { used: 17, calls: 20, fallbacks: { layout: 3 } },
      nvfp4_backward: { used: 12, calls: 12 },
    },
    unused: { weight_prefetch: 'packed_prefetch' },
  })!
  assert.match(report.lines[0], /NVFP4 底模解码.*加速解码 17 \/ 20.*数据布局 3/)
  assert.match(report.lines[1], /NVFP4 冻结层反向.*四位计算 12 \/ 12/)
  assert.doesNotMatch(report.lines[2], /packed_prefetch/)
  const info = executionDiagnosis({ op_nvfp4_decode_calls: 20, op_nvfp4_decode_used: 17 })
  assert.equal(info?.rows[0]?.fallback, 3)
})

test('compensated NVFP4 reports logical calls separately from sequence chunks', () => {
  const report = operatorReport({
    event: 'kernel_dispatch',
    seq: 1,
    time: 0,
    operators: { nvfp4_forward: { used: 5, calls: 6, chunks: 9, shared: 2, fallbacks: { rows: 1 } } },
  })!
  assert.match(
    report.lines[0],
    /NVFP4 补偿前向.*前向 5 次.*分段计算 9 次.*输入梯度 BF16.*复用激活编码 2 次.*输入行数 1/,
  )
  const info = executionDiagnosis({ op_nvfp4_forward_calls: 6, op_nvfp4_forward_used: 5 })
  assert.equal(info?.rows[0]?.fallback, 1)
})

test('grouped gradient tiles stay inside the count of logical gradients', () => {
  const sample = operatorReport({
    seq: 1,
    time: 0,
    event: 'kernel_dispatch',
    operators: {
      grouped_gemm: { used: 9, calls: 9, forward: 5, backward: 4, streamed: 3, tile_rows: 1792 },
    },
  })!
  assert.match(sample.lines[0], /分组 INT8 矩阵乘法.*输入梯度 4 次.*分段反向 3 次.*1792 行/)
  const info = executionDiagnosis({ op_grouped_gemm_calls: 9, op_grouped_gemm_used: 9 })
  assert.equal(info?.rows[0]?.fallback, 0)
})

test('FP8 shows observed directions, transposes and activation reuse separately', () => {
  const sample = operatorReport({
    seq: 1,
    time: 0,
    event: 'kernel_dispatch',
    operators: {
      fp8_gemm: {
        used: 8,
        calls: 10,
        forward: 6,
        backward: 2,
        direct: 2,
        shared: 3,
        fallbacks: { rows: 2 },
      },
    },
  })!
  assert.match(
    sample.lines[0],
    /FP8 矩阵乘法.*前向 6 次.*输入梯度 2 次.*分块转置 2 次.*复用激活编码 3 次.*输入行数 2/,
  )
  const info = executionDiagnosis({ op_fp8_gemm_calls: 10, op_fp8_gemm_used: 8 })
  assert.equal(info?.rows[0]?.fallback, 2)
})

test('execution summary separates probes from measured calls and earlier cache plans', () => {
  const sample = executionDiagnosis(contract.local_tuning.execution)!
  assert.equal(sample.rows[0].fallback, 20)
  assert.equal(sample.fused, 35)
  assert.equal(sample.prefetchMemory, '2.00 GiB')
  assert.deepEqual(sample.backends, ['cuDNN', '高效注意力'])
  assert.equal(executionDiagnosis({ updated: 20, op_int8_gemm_calls: 4, op_int8_gemm_used: 7 }), undefined)
  assert.equal(
    executionDiagnosis({ op_muon_update_calls: 0, op_muon_update_used: 0, attention_probes_math: 18 }),
    undefined,
  )
  const info = executionDiagnosis({
    op_int8_gemm_calls: 10,
    op_int8_gemm_used: 8,
    op_int8_gemm_mismatch: 1,
    op_lokr_mix_calls: 6,
    op_lokr_mix_used: 0,
    op_lokr_projections: 4,
    op_lokr_mix_mismatch: 17,
    initial_prefetched_blocks: 18,
    initial_staging: 0,
    initial_retained_projections: 5,
    attention_probes_cudnn: 2,
  })!
  assert.equal(info.rows.length, 2)
  assert.equal(info.rows[0].fallback, 2)
  assert.equal(info.rows[1].fallback, 6)
  assert.equal(info.mismatch, 1)
  assert.equal(info.fused, 4)
  assert.equal(info.prefetchMemory, '')
  assert.equal(
    executionDiagnosis({
      initial_prefetched_blocks: 0,
      initial_prefetch_host_mib: 100,
      initial_cached_gates: 1,
    })!.prefetchMemory,
    '',
  )
  assert.deepEqual(info.initial, ['权重预取 18 层（直传）', '投影缓存 5 层'])
  assert.deepEqual(info.backends, ['cuDNN'])
  assert.match(executionDiagnosis({ initial_prefetched_blocks: 2, initial_staging: 1 })!.initial[0], /中转/)
})

test('cache report counts foreground requests and does not infer old hit rates', () => {
  assert.equal(cacheDiagnosis({ ram_cache_hits: 2, cache_reads: 5 }), undefined)
  assert.equal(cacheDiagnosis({ ram_cache_hits: 4, cache_requests: 3 }), undefined)
  const stats = { ram_cache_hits: 2, cache_requests: 6, cache_reads: 12, cache_evictions: 1 }
  assert.equal(cacheDiagnosis(stats)?.percent, 33.3)
  assert.match(cacheDiagnosis(stats)!.hint, /淘汰/)
  assert.match(cacheDiagnosis({ ...stats, prefetch_limited: 1 })!.hint, /缩短/)
  assert.equal(cacheDiagnosis({ ...stats, ram_cache_hits: 6 })?.hint, '')
})
test('phase diagnosis ignores missing counters, honors warmup and separates waits', () => {
  assert.equal(diagnosis({ updated: 10 }), undefined)
  const stats = {
    profile_updates: 3,
    profile_data_ms: 24,
    profile_backward_ms: 6,
    profile_clip_ms: -1,
    profile_optimizer_ms: NaN,
  }
  const d = diagnosis(stats)!
  assert.equal(d.main, '数据与传输')
  assert.match(d.tip, /预读/)
  assert.equal(d.percent, 80)
  assert.equal(d.rows.length, 2)
  assert.match(diagnosis({ ...stats, profile_updates: 2 })!.tip, /较少/)
})
const row = { seq: 1, time: 1 }

test('direct input gradients remain a subset of the INT8 projection totals', () => {
  const report = operatorReport({
    ...row,
    event: 'kernel_dispatch',
    operators: {
      int8_gemm: {
        calls: 7,
        used: 6,
        direct_input: { used: 2, calls: 3, fallbacks: { rotation: 1 } },
        adapter_input: { used: 1, calls: 2, fallbacks: { gradient_unavailable: 1 } },
      },
    },
  })!
  assert.match(report.lines[0], /融合 6 \/ 7 次.*反向分块转置 2 \/ 3 次.*旋转格式 1/)
  assert.match(report.lines[0], /合并 LoRA 输入梯度 1 \/ 2 次.*独立输入梯度未通过校验 1/)
  const stats = executionDiagnosis({
    op_int8_gemm_calls: 7,
    op_int8_gemm_used: 6,
    op_int8_direct_calls: 3,
    op_int8_direct_used: 2,
    op_int8_adapter_input_calls: 2,
    op_int8_adapter_input_used: 1,
  })
  assert.deepEqual(
    stats?.rows.map((r) => r.label),
    ['INT8 矩阵融合', '反向分块转置', '合并 LoRA 输入梯度'],
  )
})
test('independent operator counts and unused candidates retain the real reason', () => {
  const summary = operatorReport({
    ...row,
    event: 'kernel_dispatch',
    operators: {
      lokr_mix: { used: 6, calls: 6 },
      lokr_projection: { used: 4, calls: 5, fallbacks: { gemm_fallback: 1 } },
      int8_decode: { used: 0, calls: 0 },
      adamw_update: { used: 3, calls: 3 },
    },
    unused: { fp8_decode: 'no_fp8', lokr_projection: 'not_observed' },
  })!
  assert.equal(summary.lines.length, 5)
  assert.match(summary.lines[1], /LoKr 残差融合.*4 \/ 5.*INT8 投影回退/)
  assert.match(summary.lines[2], /未单独调用/)
  assert.match(summary.lines[3], /融合更新 3 步/)
  assert.match(summary.lines[4], /没有可解码的 FP8 投影/)
  const execution = executionDiagnosis({
    op_lokr_mix_used: 6,
    op_lokr_mix_calls: 6,
    op_lokr_projections: 4,
    op_lokr_projection_used: 4,
    op_lokr_projection_calls: 5,
  })!
  // The compatibility-only residual counter must not be shown a second time.
  assert.equal(execution.fused, 0)
  assert.deepEqual(
    execution.rows.map((r) => [r.key, r.used, r.calls]),
    [
      ['lokr_mix', 6, 6],
      ['lokr_projection', 4, 5],
    ],
  )
  assert.equal(execution.rows.length, 2)
})

test('reports shape-specific optimizations independently of total GEMM calls', () => {
  const event = operatorReport({
    ...row,
    event: 'kernel_dispatch',
    operators: {
      int8_gemm: {
        used: 28,
        calls: 32,
        grouped: { sm: 84, l2_bytes: 64 * 2 ** 20, used: 5, calls: 6, fallbacks: { compiler: 1 } },
      },
      attention: {
        preference: 'auto',
        aligned_queries: 23,
        fused_queries: 12,
        variable_calls: 9,
        removed_keys: 81,
      },
      lokr_mix: { used: 44, calls: 45, fused_projections: 40, factor16_used: 33 },
    },
  })!
  assert.match(event.lines[0], /28 \/ 32.*分组遍历 5 \/ 6 次.*编译不可用 1.*84 个 SM.*L2 64 MiB/)
  assert.match(event.lines[1], /查询补齐 23.*直接补齐 12.*变长注意力 9.*81 个填充位置/)
  assert.match(event.lines[2], /44 \/ 45.*残差融合 40.*因子 16 命中 33 次/)
  const legacy = operatorReport({
    ...row,
    event: 'kernel_dispatch',
    operators: { int8_gemm: { used: 5, calls: 5 } },
  })!
  assert.doesNotMatch(legacy.lines[0], /分组遍历/)
})
test('MOSS projection audit distinguishes observed replays from unused kernels', () => {
  const report = operatorReport({
    ...row,
    event: 'kernel_dispatch',
    operators: {
      moss_projection_counts: { forward: 3155, backward: 1512, replays: 1139, matched: true },
      moss_gate_gradient: { used: 251, calls: 256, encoded: 254 },
      moss_cache_policy: { microbatches: 8, cached_gates: 140, cached_qkv: 0, cached_output: 1 },
      moss_residual_fusion: { used: 672, calls: 672, projected: 160, encoded: 512 },
    },
  })!
  assert.match(report.lines[0], /3155.*1512.*1139.*与计划一致/)
  assert.match(report.lines[1], /复用梯度编码 251 \/ 254/)
  assert.doesNotMatch(report.lines[1], /写回/)
  assert.match(report.lines[2], /140.*QKV 0.*O 1/)
  assert.match(report.lines[3], /160.*512 \/ 512/)
})

test('MOSS diagnostics count work and keep overlapped transfers separate', () => {
  const report = operatorReport({
    ...row,
    event: 'kernel_dispatch',
    operators: {
      moss_cache: {
        microbatches: 2,
        cached_gates: 56,
        cached_qkvo: 43,
        expected_replays: 92,
        planned_peak_bytes: 10485760,
      },
      moss_gate: { used: 20, calls: 21, rotated: 18, fallbacks: { layout: 1 } },
      weight_prefetch: {
        initial_blocks: 20,
        selected_blocks: 24,
        prefetched_blocks: 24,
        staging: true,
        slot_hits: 40,
        layer_requests: 42,
        copies: 42,
        copy_bytes: 2 ** 30,
        primed: 2,
        profile_batches: 4,
        wait_ms: 0.081,
        copy_ms: 118.9,
      },
      lora_backward: {
        used: 24,
        calls: 24,
        nvfp4_inverse: { used: 16, calls: 18, fallbacks: { compiler: 2 } },
      },
    },
  })!
  assert.match(report.lines[0], /2 个微批.*56 层.*43 组.*预计额外投影 92 次.*计划峰值 10 MiB/)
  assert.match(report.lines[1], /SiTU.*20 \/ 21.*ConvRot 18.*数据布局 1/)
  assert.match(report.lines[2], /双缓冲中转.*窗口命中 40 \/ 42/)
  assert.match(report.lines[2], /搬运 42.*1.00 GiB.*跨批预取 2.*复制 118.90 ms.*计算流等待 0.08 ms/)
  assert.match(report.lines[3], /24 \/ 24.*逆旋转合并 16 \/ 18 次.*编译不可用 2/)
})
test('rotation diagnostics separate base format, actual encoding and inverse transforms', () => {
  const report = (op: object) =>
    operatorReport({
      ...row,
      event: 'kernel_dispatch',
      operators: { convrot: op },
    })!.lines[0]
  assert.match(report({ status: 'unrotated', calls: 0 }), /普通 INT8，底模无需旋转/)
  const extra = operatorReport({
    ...row,
    event: 'kernel_dispatch',
    operators: {
      lora_down: { calls: 9, used: 9, packed: 3, shared: 9, rotated: 9 },
      moss_input: { calls: 6, used: 5, attention: 3, ffn: 2, fallbacks: { layout: 1 } },
    },
  })!
  assert.match(extra.lines[0], /合并 QKV 3 组.*共享 INT8 9 次.*ConvRot 9 次/)
  assert.match(extra.lines[1], /注意力 3 次.*前馈 2 次.*数据布局 1/)
  assert.match(report({ status: 'compiler', calls: 3, used: 0 }), /编译不可用.*前向编码 0 \/ 3/)
  assert.match(
    report({ calls: 3, used: 2, fallbacks: { layout: 1 }, inverse: { nvfp4: 4 } }),
    /前向编码 2 \/ 3.*数据布局 1.*逆旋转 NVFP4 4/,
  )
})
test('diagnostics distinguish planned, used, skipped and sampled operators', () => {
  const plan = operatorReport({
    ...row,
    event: 'kernel_plan',
    candidates: { int8_gemm: 'candidate', muon_update: 'unbatched' },
  })!
  assert.match(plan.title, /1 \/ 2 项可尝试/)
  assert.match(plan.lines[1], /未分组/)
  const result = operatorReport({
    ...row,
    event: 'kernel_dispatch',
    operators: {
      int8_gemm: { calls: 60, used: 49, fallbacks: { shape_policy: 10, mismatch: 1 } },
      muon_update: { calls: 4, used: 0, fallbacks: { layout: 4 } },
      attention: { preference: 'flash', probes: 2, observed: { cudnn: 2 } },
      weight_prefetch: { initial_blocks: 0, selected_blocks: 25, prefetched_blocks: 25 },
      lokr_mix: { used: 24, calls: 24, fused_projections: 18 },
      lora_backward: {
        used: 480,
        calls: 576,
        fallbacks: { mismatch: 96 },
        mismatch_shapes: [
          { rows: 4175, columns: 8192, rank: 32 },
          { rows: -1, columns: 4096, rank: 32 },
        ],
      },
    },
  })!
  assert.match(result.lines[0], /49 \/ 60.*形状策略 10.*数值校验未通过 1/)
  assert.match(result.lines[1], /0 \/ 4.*布局 4/)
  assert.match(result.lines[2], /Flash Attention.*抽样 cuDNN × 2/)
  assert.match(result.lines[3], /预取 25 层.*0 → 25/)
  assert.match(result.lines[4], /LoKr 因子混合.*24 \/ 24.*残差融合 18 次/)
  assert.match(result.lines[5], /480 \/ 576.*数值校验未通过 96.*4175×8192 \(Rank 32\)$/)
  assert.equal(operatorReport({ ...row, event: 'progress' }), undefined)
  assert.equal(operatorReport({ ...row, event: 'kernel_dispatch' }), undefined)
})
test('the split counter does not label tiled calls as fused', () => {
  const report = operatorReport({
    ...row,
    event: 'kernel_dispatch',
    operators: { moss_int8_split: { calls: 40, used: 40, fused: 38, tiled: 2, native_encode: false } },
  })!
  assert.match(report.lines[0], /高值通道分离.*分离 40 次.*矩阵融合 38 次.*分步计算 2 次.*分步编码/)
})

test('MOSS distinguishes eligible projections, measured NVFP4 calls and CPU EMA overlap', () => {
  const report = operatorReport({
    ...row,
    event: 'kernel_dispatch',
    operators: {
      nvfp4_backward: { calls: 190, used: 189, fallbacks: { rows: 1 } },
      attention: { preference: 'auto', aligned_queries: 52, short_sequences: 2 },
    },
  })!
  assert.match(report.lines[0], /NVFP4 冻结层反向.*四位计算 189 \/ 190 次.*输入行数 1/)
  assert.match(report.lines[1], /查询补齐 52 次.*短文本调度 2 次/)
  const profile = operatorReport({
    ...row,
    event: 'kernel_profile',
    clock: 'cuda',
    mean_ms: { ema: 0.91 },
    updates: 70,
    overlapped_ema_steps: 75,
  })!
  assert.equal(profile.lines[0], 'EMA　0.91 ms')
  assert.match(profile.lines[1], /75 次 CPU EMA 与前向重叠.*等待/)
})
test('only complete profiles report measured means and unrecognized events stay readable', () => {
  const event = {
    ...row,
    event: 'kernel_profile',
    clock: 'cuda',
    updates: 9,
    mean_ms: { forward: 30.456, backward: 62.042 },
  }
  assert.deepEqual(operatorReport(event)?.lines, ['前向　30.46 ms', '反向　62.04 ms'])
  assert.match(operatorReport({ ...event, partial: true })!.title, /计时预览.*CUDA.*9 次/)
  assert.match(operatorReport(event)!.title, /计时汇总.*CUDA.*9 次/)
  assert.match(operatorReport({ ...event, mean_ms: {}, truncated: true })!.title, /省略均值/)
  assert.deepEqual(operatorReport({ ...event, truncated: true })!.lines, [])
  assert.match(operatorReport({ ...event, mean_ms: {}, updates: 0 })!.title, /无完整更新/)
  assert.match(
    operatorReport({ ...row, event: 'kernel_fallback', operator: 'future', reason: 'future_reason' })!
      .title,
    /future.*future_reason/,
  )
})
