import type { Block, Catalog, Value } from './types.ts'

export const checkpointKey = 'training.gradient_checkpointing'
export const autoCheckpointKey = 'runtime.auto_checkpoint'

// Missing on a legacy or custom node still means the native boolean default.
export const automaticByDefault = (node: Block) =>
  !!node.acceleration && !['custom', 'compatible'].includes(node.acceleration)

export function hasCheckpointMode(node: Block, key: string, fields: Catalog['fields']) {
  return node.kind === 'runtime' && key === checkpointKey && !!fields[autoCheckpointKey]
}

export function checkpointChoice(node: Block) {
  const explicit = node.params[checkpointKey]
  const auto = node.params[autoCheckpointKey] ?? (explicit === undefined && automaticByDefault(node))
  if (explicit === false) return 'false'
  return auto ? 'auto' : 'true'
}

export function checkpointDefault(node: Block, key: string, fallback: Value) {
  if (
    key === 'runtime.adaptive_cache_policy' &&
    node.kind === 'runtime' &&
    (node.acceleration === 'speed' || node.acceleration === 'memory') &&
    checkpointChoice(node) === 'auto'
  )
    return node.acceleration
  return fallback
}

// Change both native switches in a single undoable edit. Explicit auto survives
// a later change to the custom strategy. Reset restores the strategy's default.
export function checkpointChange(node: Block, choice?: Value) {
  const params = { ...node.params }
  delete params[autoCheckpointKey]
  delete params[checkpointKey]
  if (choice === 'auto') params[autoCheckpointKey] = true
  else if (typeof choice === 'boolean') params[checkpointKey] = choice
  return { params }
}
