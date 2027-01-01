import { tx } from '../i18n/core.ts'
import { enabled, operatorKeys } from './conditional.ts'
import { effective } from './modules.ts'
import { branchHosts, type ReuseSetting } from './reuseSettings.ts'
import { prepareSettings, previewReuse } from './trainingReuse.ts'
import type { Params, Snapshot, Workflow } from './types.ts'

// A precision mismatch is an explicit edit to this branch, never permission
// to switch optimizer, device, offloading or the user's acceleration policy.
export function projectionSetting(w: Workflow, catalog: Snapshot, proposed: Params): ReuseSetting {
  const { host, byKind } = branchHosts(w)
  const runtime = host('runtime')
  if (!runtime || byKind('state').length) throw Error(tx('请保留当前配置，核对训练目标或续训来源。'))
  const params = effective(w, runtime, catalog.capabilities.nodes)
  const bf16 = proposed['runtime.compute_mode'] === 'fast_bf16'
  const fromInt8 = params['runtime.compute_mode'] === 'fast_int8'
  const valid = Object.entries(proposed).every(([k, v]) => {
    if (!fromInt8) {
      if (k === 'runtime.fp8_gemm' || k === 'runtime.grouped_gemm')
        return v === 'off' && ['forward', 'full'].includes(String(params[k]))
      return k === 'runtime.nvfp4_forward' && params[k] === true && v === false
    }
    if (k === 'runtime.compute_mode') return bf16
    if (k === 'runtime.base_storage') return v === (bf16 ? 'native' : 'int8')
    return k === 'runtime.moss_int8_split' && v === false && !bf16 && params[k] === true
  })
  if (!valid || !Object.keys(proposed).length) throw Error(tx('当前计算设置与调整建议不匹配，请重新预检。'))
  const values: ReuseSetting['values'] = { ...proposed }
  if (bf16) {
    // Put every affected explicit operator in the diff. The same apply path
    // used by partial reuse keeps its old value in the owner's inactive draft.
    const next = { ...params, ...proposed }
    for (const key of operatorKeys)
      if (Object.hasOwn(params, key) && enabled(key, params, 'runtime') && !enabled(key, next, 'runtime'))
        values[key] = undefined
  }
  return { id: 'hardware', title: tx('调整底模计算方式'), host: 'runtime', values }
}

export function previewProjectionFix(w: Workflow, catalog: Snapshot, proposed: Params) {
  const setting = projectionSetting(w, catalog, proposed)
  const plan = prepareSettings(w, catalog, [setting])
  return previewReuse(plan, new Set([setting.id]))
}
