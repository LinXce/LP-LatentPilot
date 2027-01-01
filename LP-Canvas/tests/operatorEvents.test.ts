import assert from 'node:assert/strict'
import test from 'node:test'
import contract from './contract-v1.json' with { type: 'json' }
import { operatorReport } from '../src/run/operatorEvents.ts'
import { cacheDiagnosis, diagnosis, executionDiagnosis } from '../src/run/diagnosis.ts'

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
  assert.match(operatorReport({ ...event, mean_ms: {}, truncated: true })!.title, /省略均值/)
  assert.deepEqual(operatorReport({ ...event, truncated: true })!.lines, [])
  assert.match(operatorReport({ ...event, mean_ms: {}, updates: 0 })!.title, /无完整更新/)
  assert.match(
    operatorReport({ ...row, event: 'kernel_fallback', operator: 'future', reason: 'future_reason' })!
      .title,
    /future.*future_reason/,
  )
})
