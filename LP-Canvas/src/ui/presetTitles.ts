import { specs } from '../client'
import type { Block } from '../flow/types'
export const attachedTitle = (n: Block) => n.label || specs.value[n.kind]?.title || n.kind
