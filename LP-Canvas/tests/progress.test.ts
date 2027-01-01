import test from 'node:test'
import assert from 'node:assert/strict'
import contract from './contract-v1.json' with { type: 'json' }
import { eventText, jobSummary, memorySummary } from '../src/run/logs.ts'
import {
  applyEvents,
  currentStep,
  percent,
  stageText,
  speed,
  updateRate,
  type EventRow,
  type Run,
} from '../src/run/protocol.ts'
test('pipeline plans and measurements are distinct from activation changes', () => {
  const row = { seq: 1, time: 0, event: 'memory_plan' }
  assert.equal(
    memorySummary({ ...row, selected_offload_blocks: 30, schedule: { depth: 42, pipeline_blocks: 30 } }),
    '显存计划 · 流水 30 块 · 驻留 12 块',
  )
  const message = { ...row, event: 'activation_policy', pipeline_streamed_blocks: 30, message: '比较' }
  assert.equal(eventText(message), '权重调度　比较')
  const measurement = memorySummary({
    ...row,
    event: 'activation_policy',
    message: '比较',
    pipeline_streamed_blocks: 30,
    pipeline_wait_pct: 1.231,
    pipeline_copy_gbps: 25.12,
    pipeline_initial_images_per_sec: 1.15,
    pipeline_candidate_images_per_sec: 1.206,
  })
  assert.equal(
    measurement,
    '权重调度 · 比较 · 等待占比 1.23% · 传输 25.1 GB/s · 原方案 1.15 张/s · 试用 1.21 张/s',
  )
})

test('frozen base reuse describes the host copy, not a VRAM allocation', () => {
  const record = {
    event: 'model_reuse',
    time: 1,
    seq: 2,
    hit: true,
    size_bytes: 3 * 2 ** 30,
    retained_bytes: 0,
  }
  assert.equal(memorySummary(record), '底模复用命中 · 系统内存副本 3.00 GiB · 本次后不再保留')
  assert.match(memorySummary({ ...record, retained_bytes: record.size_bytes })!, /保留给下一任务/)
  assert.equal(
    memorySummary({ ...record, hit: false, retained_bytes: record.size_bytes }),
    '已为下一任务暂存底模 · 系统内存副本 3.00 GiB',
  )
  assert.equal(memorySummary({ ...record, retained_bytes: undefined }), undefined)
  assert.equal(memorySummary({ ...record, size_bytes: 0 }), undefined)
})
test('weight compression is a loading event with a readable fallback', () => {
  const w4 = {
    event: 'w4a8_decode',
    seq: 7,
    time: 1,
    message: '文本编码器',
    tile_bytes: 4 * 2 ** 20,
    pinned_bytes: 8 * 2 ** 20,
  }
  assert.equal(memorySummary(w4), 'W4A8 解码 · 文本编码器 · 锁页内存双缓冲 2 × 4.0 MiB')
  assert.equal(
    memorySummary({ ...w4, event: 'w6a8_decode' }),
    'W6A8 解码 · 文本编码器 · 锁页内存双缓冲 2 × 4.0 MiB',
  )
  assert.equal(memorySummary({ ...w4, pinned_bytes: 0 }), undefined)
  assert.equal(
    eventText({ event: 'fp8_text', seq: 2, time: 1, message: '文本编码器 · 196 个投影可直接解码到 BF16' }),
    'FP8 文本解码　文本编码器 · 196 个投影可直接解码到 BF16',
  )
  assert.equal(
    eventText({
      event: 'int8_weight',
      seq: 2,
      time: 1,
      message: '底模主干 · 252 个大投影可直接解码到 BF16',
    }),
    'INT8 权重解码　底模主干 · 252 个大投影可直接解码到 BF16',
  )
  assert.equal(
    eventText({ event: 'w4a8_decode', seq: 2, time: 1, message: '文本编码器 · 200 个投影可用融合解码' }),
    'W4A8 解码　文本编码器 · 200 个投影可用融合解码',
  )
  const message = 'INT8 融合量化 6/8 个投影 · 已回退（输入布局 2）'
  assert.equal(
    eventText({
      event: 'text_graph',
      seq: 4,
      time: 1,
      message: '保留普通文本编码 · 重放与原输出不同',
    } as EventRow),
    '文本编码重放　保留普通文本编码 · 重放与原输出不同',
  )
  const row = { event: 'base_quantization', seq: 3, time: 1, message } as EventRow
  assert.equal(eventText({ ...row, load_seconds: 2.646 }), '底模加载　' + message + ' · 主干加载 2.65 秒')
  assert.match(eventText({ ...row, load_seconds: 0.002 }), /不足 0\.01 秒/)
  assert.equal(eventText({ ...row, load_seconds: -3 }), '底模加载　' + message)
  assert.equal(
    eventText({ event: 'base_quantization', seq: 3, time: 1, message } as EventRow),
    '底模加载　' + message,
  )
})
test('load progress stays separate from optimizer updates and loss history', () => {
  const run = { status: 'running', stage: 'train', seq: 3, progress: { step: 10 } } as Run
  const activity = { event: 'model_loading', seq: 4, time: 1, completed: 125, total: 252 }
  const updated = applyEvents(run, [activity], [])!
  assert.equal(stageText(updated.run), '加载底模投影 125 / 252')
  assert.equal(eventText(activity), '加载底模投影 125 / 252')
  assert.equal(updated.run.progress?.step, 10)
  assert.deepEqual(updated.points, [])
})
test('a deferred token plan updates totals and resume position without recording a step', () => {
  const { pending, confirmed } = contract.deferred_plan
  const row = { seq: 5, start_step: 0, plan: pending } as Run
  const event = { seq: 6, time: 0, ...confirmed }
  assert.equal(percent(row), 0)
  const { run, points } = applyEvents(row, [event, event], [])!
  assert.deepEqual(run.plan, confirmed.plan)
  assert.equal(currentStep(run), 2)
  assert.equal(points.length, 0)
  assert.equal(row.plan.pending, true)
  assert.match(jobSummary(event)!, /每轮 2 步 · 共 6 步/)
})

test('sample iterations, gaps, duplicates and old events do not change optimizer counters', () => {
  const row = { seq: 7, progress: { step: 3 } } as Run
  const events = [
    { seq: 6, event: 'progress', step: 2 },
    { seq: 8, event: 'progress', step: 4, epoch: 1 },
    { seq: 8, event: 'progress', step: 4 },
    { seq: 9, event: 'sample_progress', iteration: 99, step: 12 },
  ] as EventRow[]
  const a = applyEvents(row, events, [])!
  assert.equal(a.points.length, 1)
  assert.equal(a.run.progress!.step, 4)
  assert.equal(a.run.progress!.epoch, 1)
  assert.equal(a.run.activity!.iteration, 99)
  assert.equal(applyEvents(row, [events.at(-1)!], []), undefined)
})
test('log summaries distinguish independent saves and retain full details', () => {
  const row = { seq: 1, time: 0, step: 14 }
  const prepared = { ...row, event: 'prepared', items: 130, estimates: { layer_bytes: [1, 2, 3] } }
  assert.match(jobSummary(prepared)!, /输入已就绪.*130 张图片/)
  assert.match(jobSummary({ ...prepared, slider_mode: 'paired' })!, /130 对图片/)
  assert.match(jobSummary({ ...prepared, slider_mode: 'text' })!, /文本方向 · 无需图片/)
  assert.match(
    jobSummary({
      ...row,
      event: 'training',
      slider_mode: 'text',
      slider_strength: 1.5,
      total_steps: 2,
      total_epochs: 2,
    })!,
    /Slider LoRA · 文本方向 · ±1.5/,
  )
  assert.doesNotMatch(jobSummary(prepared)!, /layer_bytes/)
  assert.match(eventText(prepared), /layer_bytes/)
  assert.equal(
    jobSummary({ ...row, event: 'tokens', unique: 2, longest: 10, limit: 0 }),
    '文本编码 · 2 条不同文本 · 最长 10 Token',
  )
  assert.equal(jobSummary({ ...row, event: 'saving', state: true }), '第 14 步 · 正在保存续训检查点')
  assert.equal(jobSummary({ ...row, event: 'saving', weights: true }), '第 14 步 · 正在保存权重')
  assert.equal(jobSummary({ ...row, event: 'saving' }), undefined)
  assert.equal(
    jobSummary({ ...row, event: 'sample', index: 1, width: 768, height: 512, seed: 0 }),
    '第 14 步 · 样图 2 · 768 × 512 · 种子 0',
  )
})

test('resumed meter starts at the checkpoint and cache counts end with their stage', () => {
  const run = {
    status: 'running',
    stage: 'cache-text',
    seq: 4,
    activity: { event: 'cache', items: 5, total: 5 },
    progress: null,
    start_step: 2,
    plan: { total_steps: 4 },
  } as Run
  assert.equal(currentStep(run), 2)
  assert.equal(percent(run), 50)
  assert.equal(stageText(run), '文本缓存 5 / 5')
  assert.equal(stageText({ ...run, stage: 'train' }), '训练')
  for (const event of ['status', 'stage']) {
    const next = applyEvents(run, [{ seq: 5, time: 0, event, stage: 'train' }], [])!.run
    assert.equal(next.activity, null)
    assert.equal(stageText(next), '训练')
    assert.equal(percent(next), 50)
    const after = applyEvents(next, [{ seq: 6, time: 0, event: 'progress', step: 3 }], [])!.run
    assert.equal(currentStep(after), 3)
    assert.equal(percent(after), 75)
  }
  assert.equal(percent({ ...run, plan: { total_steps: 0 } }), 0)
})
test('phase peaks distinguish GPU tensors, allocator and process memory, including older runs', () => {
  const row = { seq: 1, time: 0 }
  const stage = { ...row, event: 'stage', stage: 'cache-text', status: 'completed' } as unknown as EventRow
  const stats = { peak_allocated_mib: 162.14, peak_reserved_mib: 288, peak_process_mib: 2048 }
  assert.equal(eventText(stage), '文本缓存 完成')
  assert.equal(eventText({ ...stage, encoding_device: null }), '文本缓存 完成 · 全部复用缓存')
  assert.equal(eventText({ ...stage, encoding_device: 'cuda' }), '文本缓存 完成 · CUDA 编码')
  assert.equal(
    eventText({ ...stage, stage: 'cache-latents', encoding_device: 'cpu' }),
    '图像缓存 完成 · CPU 编码',
  )
  assert.equal(
    eventText({ ...stage, ...stats }),
    '文本缓存 完成 · 显存分配峰值 162.1 MiB · 显存预留峰值 288.0 MiB · 进程内存峰值 2.00 GiB',
  )
  assert.match(
    memorySummary({ ...row, event: 'completed', ...stats })!,
    /训练结束.*显存分配峰值.*进程内存峰值/,
  )
  assert.equal(
    memorySummary({ ...row, event: 'stopped', peak_process_mib: 1536 }),
    '收到停止响应 · 进程内存峰值 1.50 GiB',
  )
  assert.equal(memorySummary({ ...row, event: 'completed', peak_allocated_mib: 0 }), undefined)
})

test('memory log separates optional activation estimates from actual prefetch', () => {
  const row = { seq: 1, time: 0 }
  assert.equal(memorySummary({ ...row, event: 'other' }), undefined)
  assert.match(
    memorySummary({
      ...row,
      event: 'low_vram',
      projections: 252,
      pinned_bytes: 0,
      optimizer_host_bytes: 2 ** 26,
    })!,
    /极低显存模式.*252.*64.0 MiB.*普通内存/,
  )
  assert.match(
    memorySummary({
      ...row,
      event: 'low_vram',
      projections: 20,
      pinned_bytes: 2 ** 22,
      conditioning_host_bytes: 2 ** 24,
    })!,
    /条件层内存预计 16.0 MiB.*权重换入缓冲 4.0 MiB/,
  )
  assert.equal(
    memorySummary({ ...row, event: 'nvfp4_backward', projections: 252 }),
    'NVFP4 反向 · 本机校验通过 · 可用冻结投影 252 个',
  )
  assert.match(
    memorySummary({ ...row, event: 'acceleration', prefetched_blocks: 28, retained_projections: 16 })!,
    /跳过注意力投影重算 16 层/,
  )
  assert.equal(
    memorySummary({ ...row, event: 'int8_kernels', vector_gradient: true }),
    'INT8 算子 · 并行梯度量化',
  )
  assert.equal(
    memorySummary({
      ...row,
      event: 'moss_ffn',
      cached_gates: 7,
      split_down: 32,
      retention_bytes: 50 * 2 ** 20,
    }),
    'MOSS 前馈层 · 缓存门控 7 层 · 跳过下投影重算 32 层 · 预计激活缓存 50.0 MiB',
  )
  assert.equal(
    memorySummary({ ...row, event: 'lora_up_summary', fused_calls: 0, fallback_calls: 12 }),
    'LoRA 上投影 · 融合 0 次 · addmm 12 次（含重算）',
  )
  assert.equal(
    memorySummary({
      ...row,
      event: 'int8_kernels',
      vector_decode: true,
      convrot_projections: 252,
      convrot_impl: 'mma',
    }),
    'INT8 算子 · 向量反量化 · ConvRot Tensor Core 可用投影 252 个',
  )
  assert.equal(
    memorySummary({ ...row, event: 'int8_kernels', convrot_status: 'unrotated' }),
    'INT8 算子 · 普通 INT8，底模无需旋转',
  )
  assert.equal(
    memorySummary({ ...row, event: 'lora_up', ranks: [16, 32], projections: 192 }),
    'LoRA 上投影融合 · 192 个候选投影 · Rank 16、32',
  )
  assert.equal(
    memorySummary({ ...row, event: 'lora_up_fallback', rank: 16, rows: 4269, columns: 6144 }),
    'LoRA 上投影沿用 addmm · 4269 × 6144 · Rank 16',
  )
  assert.equal(
    memorySummary({ ...row, event: 'norm_rope', head_width: 128 }),
    'Q/K 归一化与旋转融合 · 每头 128 维',
  )
  assert.equal(
    memorySummary({ ...row, event: 'memory_plan', selected_offload_blocks: 0, retention_bytes: 0 }),
    '显存计划 · 卸载 0 层 · 激活缓存预算 0.0 MiB',
  )
  assert.equal(
    memorySummary({
      ...row,
      event: 'memory_plan',
      selected_offload_blocks: 32,
      budget_device_bytes: 6 * 2 ** 30,
      free_device_bytes: 9 * 2 ** 30,
      planning_device_bytes: 5.75 * 2 ** 30,
      estimated_after_offload_bytes: 5.5 * 2 ** 30,
    }),
    '显存计划 · 卸载 32 层 · 可用预算 5.75 GiB · 预计占用 5.50 GiB',
  )
  assert.match(
    memorySummary({
      ...row,
      event: 'memory_plan',
      selected_offload_blocks: 10,
      retention_bytes: 100 * 2 ** 20,
      schedule: { auto_checkpoint: true, checkpoint_eager: true, checkpoint_reason: '启动时免重算' },
    })!,
    /梯度重算（自动） · 启动时免重算 · 免重算激活预算 100.0 MiB/,
  )
  assert.match(
    memorySummary({ ...row, event: 'acceleration', prefetched_blocks: 7, staging: true })!,
    /预取 7 层 · 双缓冲暂存/,
  )
})
test('mean speed uses only updates committed by this invocation, never the resumed step', () => {
  assert.equal(updateRate({ step: 249, updated: 9, seconds: 123, update_seconds: 20 }), '0.45 it/s')
  assert.equal(updateRate({ updated: 1, update_seconds: 750 }), '<0.01 it/s')
  assert.equal(updateRate({ step: 249, update_seconds: 20 }), undefined)
  for (const v of [NaN, 0, Infinity, -1]) {
    assert.equal(updateRate({ updated: 4, update_seconds: v }), undefined)
    assert.equal(updateRate({ updated: v, update_seconds: 4 }), undefined)
  }
})
test('high rate replay keeps bounded chart, missing speed stays unknown', () => {
  const n = 100000
  let run = { seq: 0, progress: null } as Run
  let values = applyEvents(run, [], [])!.points
  for (let s = 0; s < n; s += 200) {
    const data = applyEvents(
      run,
      Array.from({ length: 200 }, (_, i) => ({
        seq: s + i + 1,
        event: 'progress',
        step: s + i + 1,
        time: 1,
      })),
      values,
    )!
    values = data.points
    run = data.run
  }
  assert.equal(run.progress?.step, n)
  assert.equal(values.length, 1000)
  assert.equal(speed(0), '—')
  assert.equal(speed(0.25), '0.25 it/s')
  assert.equal(speed(0.58880738), '0.59 it/s')
  assert.equal(speed(0.004), '<0.01 it/s')
})
