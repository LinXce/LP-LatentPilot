import data from '../catalog.json' with { type: 'json' }
import type { Snapshot } from './types.ts'

export const offline = data as unknown as Snapshot
export const modelKey = 'components.base_model'
export const adapterKey = 'components.adapter'
