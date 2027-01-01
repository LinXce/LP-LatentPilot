import { tx } from '../i18n/core.ts'
import { branchIndex, users } from './branches.ts'
import { before, branchCatalog, link, newBlock, readWorkflow } from './graph.ts'
import { effective, parts } from './modules.ts'
import { inputPosition, optionalSettings } from './parameterSections.ts'
import { parameterValue } from './parameterInfo.ts'
import { fieldOwner, reviewBranch } from './preparation.ts'
import { acceptsField, providers, providedKeys } from './valueLinks.ts'
import { branchHosts, reuseSettings, strategyKey, type ReuseSetting } from './reuseSettings.ts'
import { policies, policyOf, type Policy } from './acceleration.ts'
import { isDuration, durationKey } from './duration.ts'
import { isWarmup, warmupKey } from './warmup.ts'
import { ranges } from './layers.ts'
import { label } from './labels.ts'
import { sinks } from './outputLinks.ts'
import type { Block, Field, Snapshot, Value, Workflow } from './types.ts'
import type { Snapshot as RunSnapshot } from '../run/protocol.ts'

export type ReuseChange = {
  owner: string
  key: string
  title: string
  before: string
  after: string
  value?: Value
}
type Choice = Pick<ReuseSetting, 'id' | 'title' | 'reason' | 'note'> & {
  changes: ReuseChange[]
  add?: Block
}
export type ReusePlan = { original: Workflow; catalog: Snapshot; options: Choice[] }

function display(key: string, value: Value | undefined, field: Field) {
  if (value === undefined) return tx('未启用')
  if (Array.isArray(value) && value.length) {
    if (key.endsWith('.blocks')) return tx('{0} 层', ranges(value as number[]))
    if (key === 'sample.prompts')
      return value
        .map((v) =>
          typeof v === 'object' && 'prompt' in v
            ? v.prompt + ' · ' + v.width + ' × ' + v.height
            : String(v),
        )
        .join('\n')
    return value.join(', ')
  }
  return parameterValue(key, field, value, tx('无'))
}
const same = (a: unknown, b: unknown) =>
  a === b || (Array.isArray(a) && Array.isArray(b) && JSON.stringify(a) === JSON.stringify(b))

// Map the recorded branch by role and field, never by node id or graph order.
// Missing optional hosts are staged here, not inserted until the user applies.
export function prepareReuse(w: Workflow, record: RunSnapshot, catalog: Snapshot): ReusePlan {
  const source = readWorkflow(JSON.stringify(record.flow))
  source.target = record.target
  return prepareSettings(w, catalog, reuseSettings(source, record, w, catalog))
}

// Both history and automatic setup edit the same real field owners, never a
// flattened temporary configuration. Preview and apply share validation.
export function prepareSettings(w: Workflow, catalog: Snapshot, settings: ReuseSetting[]): ReusePlan {
  const { task, host } = branchHosts(w)
  const specs = catalog.capabilities.nodes
  const optional = optionalSettings(w, specs, task)
  const additions = new Map<string, Block>()
  const options: Choice[] = settings.map(({ id, title, host: kind, values, reason, note }) => {
    const choice: Choice = { id, title, reason, note, changes: [] }
    if (reason) return choice
    const block = host(kind)
    if (!block && optional.includes(kind)) {
      if (!additions.has(kind)) {
        const n = newBlock(kind, 0, 0, kind === 'sample' ? { 'sample.enabled': false } : {})
        if (kind === 'runtime') n.acceleration = 'custom'
        additions.set(kind, n)
      }
      choice.add = additions.get(kind)
    }
    const root = block ?? choice.add
    if (!root || specs[root.kind]?.version !== root.version)
      return { ...choice, reason: tx('当前分支没有可匹配的{0}', tx(specs[kind]?.title ?? kind)) }
    const fields = branchCatalog(w, block ?? task, catalog).fields
    const current = effective(w, root, specs)
    for (const [key, value] of Object.entries(values)) {
      let owner = root
      if (key === strategyKey) {
        const before = policyOf(root)
        if (before === value) continue
        choice.changes.push({
          owner: root.id,
          key,
          title: tx('加速策略'),
          before: policies[before],
          after: policies[value as Policy],
          value,
        })
      } else {
        const field = fields[key]
        if (!field) {
          if (value !== undefined) choice.reason = tx('当前引擎不支持 {0}', key)
          continue
        }
        const previous = current[key]
        const otherUnit =
          (isDuration(key) && durationKey(current) !== key) || (isWarmup(key) && warmupKey(current) !== key)
        const before = previous ?? (otherUnit ? undefined : field.default)
        // For an automatic strategy, an explicit default still pins an operator.
        const manual = id === 'runtime' || (id === 'hardware' && key === 'runtime.compute_mode')
        const changingUnits = key === 'training.learning_rate' && id === 'optimizer'
        if (
          value === undefined
            ? previous === undefined
            : !changingUnits && same(manual ? previous : before, value)
        )
          continue
        owner = fieldOwner(w, root, key, specs)
        if (owner.kind === 'value' || providedKeys(providers(w, owner)).includes(key))
          choice.reason = tx('{0} 由共享参数控制，请先解除绑定', label(key))
        else if (
          specs[owner.kind]?.version !== owner.version ||
          !acceptsField(owner.kind, key, field.owner, specs[owner.kind]) ||
          parts(w, owner, specs).some((p) => p.invalid && p.fields.includes(key))
        )
          choice.reason = tx('{0} 的来源连接不兼容', label(key))
        if (
          field.path &&
          (typeof value !== 'string' ||
            !/^@[a-zA-Z0-9_-]+(?:\/[^\\\0]*)?$/.test(value) ||
            value.split('/').includes('..'))
        )
          choice.reason = tx('旧记录中没有可复用的本机路径引用')
        const auto = tx('跟随策略或默认值')
        choice.changes.push({
          owner: owner.id,
          key,
          title: changingUnits ? tx('学习率 / Prodigy 倍率') : label(key),
          before: manual && previous === undefined ? auto : display(key, before, field),
          after: manual && value === undefined ? auto : display(key, value, field),
          value,
        })
      }
      if (users(w, owner.id).length > 1)
        choice.reason = tx(
          '{0} 被多个训练目标共用，请先拆为独立节点',
          owner.label || tx(specs[owner.kind].title),
        )
      if (choice.reason) break
    }
    if (!choice.reason && !choice.changes.length) choice.reason = tx('与当前设置一致')
    return choice
  })
  return { original: w, options, catalog }
}

function issues(w: Workflow, catalog: Snapshot) {
  const checks = reviewBranch(
    w,
    w.target,
    catalog.capabilities.nodes,
    (n) => branchCatalog(w, n, catalog).fields,
  )
  const result = checks.flatMap((row) =>
    row.issues.map((issue) => ({
      id: [row.node.id, issue.field, issue.port, issue.message].join(':'),
      message: issue.message,
    })),
  )
  const runtime = before(w, w.target, 'runtime')
  if (runtime) {
    const cfg = branchCatalog(w, runtime, catalog)
    const params = effective(w, runtime, catalog.capabilities.nodes)
    const matches = (required: Record<string, Value>) =>
      Object.entries(required).every(([k, v]) => (params[k] ?? cfg.fields[k]?.default) === v)
    for (const rule of cfg.compatibility?.requirements ?? []) {
      if (matches(rule.when) && !matches(rule.requires))
        result.push({ id: runtime.id + ':' + rule.detail, message: tx(rule.detail) })
    }
  }
  return result
}

export function previewReuse(plan: ReusePlan, chosen: ReadonlySet<string>) {
  const { original: w, options, catalog } = plan
  const task = branchIndex(w).byId.get(w.target)!
  const selected = options.filter((o) => chosen.has(o.id))
  if (!chosen.size || selected.length !== chosen.size) throw Error(tx('请先选择要复用的参数'))
  const nodes = [...w.nodes],
    edges = [...w.edges]
  const changed = new Map<string, Block>()
  const added = new Set<string>()
  const changes: ReuseChange[] = []
  for (const option of selected) {
    if (option.reason) throw Error(option.reason)
    if (option.add && !added.has(option.add.id)) {
      const n = option.add
      added.add(n.id)
      nodes.push({ ...n, ...inputPosition({ ...w, nodes, edges }, task, n.kind) })
      edges.push(sinks.includes(n.kind) ? link(task.id, n.id, n.kind) : link(n.id, task.id, n.kind))
    }
    for (const change of option.changes) {
      const { owner, key, value } = change
      const original = nodes.find((n) => n.id === owner)!
      let n = changed.get(owner)
      if (!n) {
        n = { ...original, params: { ...original.params }, inactive: { ...original.inactive } }
        changed.set(owner, n)
      }
      if (key === strategyKey) n.acceleration = value as Policy
      else if (value === undefined || value === '') {
        if (key in n.params) n.inactive![key] = n.params[key]
        delete n.params[key]
      } else {
        n.params[key] = Array.isArray(value) ? JSON.parse(JSON.stringify(value)) : value
        if (key === 'training.learning_rate' && option.id === 'optimizer' && key in original.params)
          n.inactive![key] = original.params[key]
        else delete n.inactive![key]
      }
      if ((option.id === 'runtime' || option.id === 'hardware') && n.drafts?.acceleration_mode) {
        n.drafts = { ...n.drafts }
        delete n.drafts.acceleration_mode
      }
      changes.push(change)
    }
  }
  const next = { ...w, nodes: nodes.map((n) => changed.get(n.id) ?? n), edges }
  // Reject new conflicts without making existing missing paths block editing.
  readWorkflow(JSON.stringify(next))
  const existing = new Set(issues(w, catalog).map((i) => i.id))
  const failure = issues(next, catalog).find((i) => !existing.has(i.id))
  if (failure) throw Error(failure.message)
  return { next, changes, added: next.nodes.filter((n) => added.has(n.id)) }
}
