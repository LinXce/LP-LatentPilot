import { tx } from '../i18n/core.ts'
import { branchIndex } from './branches.ts'
import { fieldOwner } from './preparation.ts'
import type { Block, Spec, Workflow } from './types.ts'

export const splitKey = 'data.validation_split'
export const roleKey = 'data.validation_only'
export const isValidation = (key: string) => key === roleKey || key === splitKey

type Specs = Record<string, Spec>

// Follow only the data inputs. Using the training branch would omit detached
// previews and include unrelated datasets wired to the same training task.
function datasetsFor(w: Workflow, n: Block) {
  const { outgoing, byId } = branchIndex(w)
  const found = new Set<Block>()
  const seen = new Set<string>()
  function visit(current: Block) {
    if (seen.has(current.id)) return
    seen.add(current.id)
    if (current.kind === 'dataset') {
      found.add(current)
      return
    }
    for (const link of outgoing.get(current.id) ?? []) {
      if (!['value', 'subset', 'validation'].includes(link.port)) continue
      const child = byId.get(link.target)
      if (child) visit(child)
    }
  }
  visit(n)
  return [...found]
}
export function validationGroups(w: Workflow, n: Block, specs: Specs) {
  const { incoming, byId } = branchIndex(w)
  return datasetsFor(w, n).map((group) => {
    const owner = fieldOwner(w, group, splitKey, specs)
    const folders = (incoming.get(group.id) ?? []).flatMap((e) => {
      const source = byId.get(e.source)
      if (e.port !== 'subset' || source?.kind !== 'subset') return []
      const role = fieldOwner(w, source, roleKey, specs)
      return [{ source, role, held: role.params[roleKey] === true }]
    })
    return { group, owner, folders, held: folders.filter((f) => f.held).map((f) => f.source.id) }
  })
}
export type ValidationGroup = ReturnType<typeof validationGroups>[number]

export function previousSplit(owner: Block) {
  return Number(owner.params[splitKey] || owner.inactive?.[splitKey] || 0)
}

// Commit the ratio and folder roles in one undo step. Never reassign a
// directory in another graph or silently select the last training folder.
export function assignValidation(w: Workflow, view: ValidationGroup, ids: string[]) {
  const { owner, group, folders } = view
  const held = new Set(ids)
  if (!folders.length || held.size >= folders.length) throw Error(tx('请至少保留一个训练目录'))
  if (ids.some((id) => !folders.some((f) => f.source.id === id)))
    throw Error(tx('数据集已改变，请重新选择'))
  const changes = new Map<string, Block>()
  function replace(n: Block, edited: Block) {
    if (datasetsFor(w, n).some((d) => d !== group))
      throw Error(tx('此设置还由其他数据集处理节点使用，请先拆分共享来源'))
    changes.set(n.id, edited)
  }
  for (const row of folders) {
    const { role } = row
    const next = held.has(row.source.id)
    if (next === row.held) continue
    if (folders.some((f) => f.role === role && held.has(f.source.id) !== next))
      throw Error(tx('共用一个参数的目录不能分开指定，请先断开共享参数'))
    const params = { ...role.params }
    if (next || role.kind === 'value') params[roleKey] = next
    else delete params[roleKey]
    const inactive = { ...role.inactive }
    const regularization = 'data.regularization'
    if (next && params[regularization]) {
      inactive[regularization] = params[regularization]
      delete params[regularization]
    } else if (!next && inactive[regularization]) {
      params[regularization] = inactive[regularization]
      delete inactive[regularization]
    }
    const share = 'data.sampling_share'
    if (next && Number(params[share]) > 0) {
      inactive[share] = params[share]
      delete params[share]
    } else if (!next && Number(inactive[share]) > 0 && !('data.repeats' in params)) {
      params[share] = inactive[share]
      delete inactive[share]
    }
    replace(role, { ...role, params, inactive })
  }
  const params = { ...owner.params },
    inactive = { ...owner.inactive }
  if (held.size && Number(params[splitKey]) > 0) {
    inactive[splitKey] = params[splitKey]
    if (owner.kind === 'value') params[splitKey] = 0
    else delete params[splitKey]
    replace(owner, { ...owner, params, inactive })
  } else if (!held.size && !Number(params[splitKey]) && Number(inactive[splitKey]) > 0) {
    params[splitKey] = inactive[splitKey]
    delete inactive[splitKey]
    replace(owner, { ...owner, params, inactive })
  }
  return changes.size ? { nodes: w.nodes.map((n) => changes.get(n.id) ?? n) } : undefined
}
