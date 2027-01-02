import { tx } from '../i18n/core.ts'
import type { Params, Value, Workflow } from './types.ts'
import { modelKey, offline, readWorkflow } from './graph.ts'
import { parts } from './modules.ts'
import { modelPaths } from './modelSwitch.ts'
import { pairedFields } from './slider.ts'
import { editsOf } from './datasetEdits.ts'
import { encodeWorkflow } from './workflowSize.ts'
import { exchange } from './documents.ts'

type Kind = 'model' | 'dataset' | 'pair' | 'output'
type Group = { kind: Kind; base?: string }
type Cell = { params: Params; key: string }
type Binding = Group & { cells: Cell[] }
type Identify = Group & { values: Params }
type Resolve = Group & { fields: string[]; token: string }
export interface LinkService {
  identify(entries: Identify[]): Promise<(string | null)[]>
  resolve(entries: Resolve[]): Promise<(Params | null)[]>
}

const pathKeys = new Set(
  Object.values(offline.catalogs).flatMap((c) =>
    Object.keys(c.fields).filter((k) => c.fields[k].path || k === 'model.search_dirs'),
  ),
)
const fileOnly = new Set(['output.directory', 'runtime.cache_dir', 'model.cache_dir'])
const named = /^@(model|dataset|pair|output)\//
const pending = /^@unbound\//
const local =
  /(?:[a-z]:\\|(?:^|[^a-z])[a-z]:\/|\\\\|(?:^|[\s="'(（：])\/{1,2}[^/\s]|file:\/|@(?:data|models|output|restore|imports|cache)_)/i
function reference(value: Value) {
  return typeof value === 'string'
    ? value
    : Array.isArray(value) && value.length === 1 && typeof value[0] === 'string'
      ? value[0]
      : ''
}
export function linkCount(w: Workflow) {
  let count = 0,
    matchable = 0
  for (const n of w.nodes) {
    for (const p of [n.params, n.subset_defaults]) {
      if (!p) continue
      for (const [k, v] of Object.entries(p)) {
        if (!pathKeys.has(k)) continue
        const token = reference(v)
        if (named.test(token)) {
          count++
          matchable++
        } else if (pending.test(token)) count++
      }
    }
  }
  return { count, matchable }
}

// The host owns the resource, even when separate DiT / VAE / mask nodes
// provide its paths. Keep the physical cell on the original provider.
function groups(w: Workflow) {
  const found: Binding[] = []
  for (const n of w.nodes) {
    const kind = (
      { model: 'model', subset: 'dataset', slider: 'pair', output: 'output' } as Record<string, Kind>
    )[n.kind]
    if (!kind || offline.capabilities.nodes[n.kind]?.version !== n.version) continue
    const keys =
      kind === 'model'
        ? modelPaths
        : kind === 'pair'
          ? pairedFields
          : kind === 'dataset'
            ? ['data.directory', 'data.mask_directory']
            : ['output.parent']
    const inputs = parts(w, n)
    const cells: Cell[] = []
    for (const key of keys) {
      const part = inputs.find((p) => p.fields.includes(key))
      if (part?.invalid) continue
      const params = (part?.source ?? n).params
      const v = params[key]
      if (v && (!Array.isArray(v) || v.length)) cells.push({ params, key })
    }
    if (cells.length)
      found.push({
        kind,
        ...(kind === 'model' ? { base: String(n.params[modelKey] ?? 'moss_image_base') } : {}),
        cells,
      })
  }
  return found
}
function consistentToken({ cells, kind }: Binding) {
  const token = reference(cells[0].params[cells[0].key])
  return token.startsWith('@' + kind + '/') &&
    token.length <= 1200 &&
    !local.test(token) &&
    cells.every((c) => reference(c.params[c.key]) === token)
    ? token
    : ''
}
function identify({ cells, ...group }: Binding) {
  return { ...group, values: Object.fromEntries(cells.map((c) => [c.key, c.params[c.key]])) }
}
const marker = (key: string, token: string) => (key === 'model.search_dirs' ? [token] : token)

// Detached copies only. Never modify a live draft, module, or task snapshot.
export async function sharedWorkflow(w: Workflow, engine: string, service?: LinkService) {
  const copy: Workflow = JSON.parse(encodeWorkflow(exchange(w, engine)))
  delete copy.from_run
  const bindings = groups(copy)
  const candidates = bindings.filter(
    (b) =>
      b.kind !== 'output' &&
      !consistentToken(b) &&
      b.cells.every(({ key, params }) =>
        [params[key]].flat().every((v) => typeof v === 'string' && v.startsWith('@')),
      ),
  )
  const matches = service && candidates.length ? await service.identify(candidates.map(identify)) : []
  const selected = new Map(candidates.map((b, i) => [b, matches[i]]))
  const assignments = new Map<Params, Map<string, string>>()
  for (const b of bindings) {
    const token = b.kind === 'output' ? '@output/default' : consistentToken(b) || selected.get(b) || ''
    for (const { params, key } of b.cells) {
      let fields = assignments.get(params)
      if (!fields) assignments.set(params, (fields = new Map()))
      // One shared component must not silently take the last model's path.
      fields.set(key, fields.has(key) && fields.get(key) !== token ? '' : token)
    }
  }
  let removed = 0,
    unbound = 0
  for (const n of copy.nodes) {
    if (offline.capabilities.nodes[n.kind]?.version !== n.version)
      throw Error(tx('无法检查未知节点的私有参数，请使用本机保存并核对文件后再分享。'))
    delete n.origin
    delete n.dataset_id
    delete n.inactive
    delete n.drafts
    // Native subset imports already put the inherited options on every
    // dataset. Avoid an invisible, uneditable second path to the old mask.
    if (n.subset_defaults) {
      for (const key of pathKeys) delete n.subset_defaults[key]
      delete n.subset_defaults['data.mask_invert']
      delete n.subset_defaults['data.mask_floor']
    }
    for (const p of [n.params, n.subset_defaults]) {
      if (!p) continue
      if (p['data.edits']) {
        const edits = editsOf(p),
          tags = edits.filter((e) => 'action' in e)
        removed += edits.length - tags.length
        if (tags.length) p['data.edits'] = tags
        else delete p['data.edits']
      }
      for (const [key, v] of Object.entries(p)) {
        if (!pathKeys.has(key)) continue
        if (fileOnly.has(key) || !v || (Array.isArray(v) && !v.length)) {
          delete p[key]
          continue
        }
        const token = assignments.get(p)?.get(key)
        p[key] = marker(key, token || '@unbound/' + ++unbound)
      }
    }
  }
  // User-authored labels and prompts can themselves contain literal paths.
  // Redact whole text values rather than guessing where a path with spaces ends.
  let redacted = 0
  const raw = JSON.stringify(copy, (key, value) => {
    if (local.test(key)) throw Error(tx('有自定义键包含本机路径，请修改后再分享。'))
    if (typeof value === 'string' && local.test(value)) {
      redacted++
      return tx('[已隐藏本机路径]')
    }
    return value
  })
  return { flow: readWorkflow(raw), removed, unbound, redacted }
}

export async function bindWorkflow(w: Workflow, service?: LinkService) {
  const original = linkCount(w)
  if (!service || !original.matchable) return { flow: w, matched: 0, ...original }
  const copy: Workflow = JSON.parse(encodeWorkflow(w))
  const bindings = groups(copy).filter(consistentToken)
  if (!bindings.length) return { flow: w, matched: 0, ...original }
  const rows = await service.resolve(
    bindings.map((b) => ({
      kind: b.kind,
      ...(b.base ? { base: b.base } : {}),
      fields: b.cells.map((c) => c.key),
      token: consistentToken(b),
    })),
  )
  const skipped = new Set<Binding>()
  for (const [i, b] of bindings.entries()) {
    const result = rows[i]
    if (!result || b.cells.some((c) => !Object.hasOwn(result, c.key))) skipped.add(b)
  }
  // If two hosts use a single provider, either both bind or neither does.
  const owners = new Map<Params, Binding[]>()
  for (const b of bindings) {
    for (const { params } of b.cells) {
      let previous = owners.get(params)
      if (!previous) owners.set(params, (previous = []))
      previous.push(b)
    }
  }
  for (const b of skipped)
    for (const c of b.cells) for (const other of owners.get(c.params) ?? []) skipped.add(other)
  for (const [i, b] of bindings.entries()) {
    if (!skipped.has(b)) for (const { params, key } of b.cells) params[key] = rows[i]![key]
  }
  const counts = linkCount(copy)
  const matched = original.count - counts.count
  return { flow: matched ? readWorkflow(encodeWorkflow(copy)) : w, matched, ...counts }
}
