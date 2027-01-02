import { tx } from '../i18n/core.ts'
import type { Block, Field, Workflow } from './types.ts'
import { branchIndex } from './branches.ts'
import { upstream } from './graph.ts'
import { dataStages, sources } from './dataStages.ts'
import { operatorIssues } from './operatorChecks.ts'
import { hints, type Hint } from './hints.ts'
import { parts, type Specs } from './modules.ts'
import { providers, providerFor } from './valueLinks.ts'

const pathFields: Record<string, string> = {
  model: 'model.root',
  dit: 'model.transformer',
  text_encoder: 'model.text_encoder',
  tokenizer: 'model.tokenizer',
  vae: 'model.vae',
  subset: 'data.directory',
  output: 'output.parent',
  state: 'resume.state',
  weights: 'resume.weights',
}
const order = Object.keys(pathFields)
order.splice(order.indexOf('output'), 0, 'slider')
export type ReviewItem = { node: Block; title: string; path?: string; issues: Hint[] }
export function fieldOwner(w: Workflow, node: Block, field: string, specs: Specs) {
  const visited = new Set<string>()
  let owner = node
  while (!visited.has(owner.id)) {
    visited.add(owner.id)
    const part = parts(w, owner, specs).find((p) => p.source && p.fields.includes(field))
    if (!part?.source) return providerFor(providers(w, owner), field) ?? owner
    owner = part.source
  }
  return node
}

// Only evaluate the selected branch. Advisory hints never authorize a download
// or replace service validation. Linked values must be fixed on their real owner.
export function reviewBranch(
  w: Workflow,
  target: string,
  specs: Specs,
  fieldsFor: (n: Block) => Record<string, Field>,
) {
  const index = branchIndex(w)
  const task = index.byId.get(target)
  if (!task || !['train', 'preview'].includes(task.kind)) return []
  const active = upstream(w, target)
  const entries = new Map<string, ReviewItem>()
  const titles = new Map<string, number>()
  for (const node of w.nodes) {
    if (!active.has(node.id)) continue
    const spec = specs[node.kind]
    const title = node.label || (spec ? tx(spec.title) : node.kind)
    titles.set(title, (titles.get(title) ?? 0) + 1)
    const path =
      Object.hasOwn(pathFields, node.kind) && spec?.version === node.version
        ? pathFields[node.kind]
        : undefined
    entries.set(node.id, { node, title, path, issues: [] })
  }
  const seen = new Map<string, number>()
  for (const row of entries.values()) {
    if ((titles.get(row.title) ?? 0) > 1) {
      const i = (seen.get(row.title) ?? 0) + 1
      seen.set(row.title, i)
      row.title += ' ' + i
    }
    const n = row.node
    for (const issue of hints(w, n, specs[n.kind], fieldsFor(n))) {
      const dest = issue.field ? fieldOwner(w, n, issue.field, specs) : n
      const sink = entries.get(dest.id) ?? row
      if (
        !sink.issues.some(
          (p) => p.field === issue.field && p.port === issue.port && p.message === issue.message,
        )
      )
        sink.issues.push(issue)
    }
  }
  for (const { host, ...issue } of operatorIssues(w, task, specs, fieldsFor(task))) {
    const dest = fieldOwner(w, host, issue.field, specs)
    entries.get(dest.id)?.issues.push(issue)
  }
  const rank = (item: ReviewItem) =>
    item.path || item.node.kind === 'slider' ? order.indexOf(item.node.kind) : order.length
  const result = [...entries.values()]
  const schedule = result.find((r) => r.node.kind === 'data_schedule')
  // An inserted first stage can occur last in the file. Show its source
  // first when binding folders, in the order used by the trainer.
  const positions = new Map<string, number>()
  for (const { processor } of dataStages(w, schedule?.node))
    for (const n of sources(w, processor)) if (!positions.has(n.id)) positions.set(n.id, positions.size)
  return result.sort(
    (a, b) => rank(a) - rank(b) || (positions.get(a.node.id) ?? 0) - (positions.get(b.node.id) ?? 0),
  )
}
