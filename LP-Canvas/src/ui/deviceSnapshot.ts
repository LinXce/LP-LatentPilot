import { shallowRef } from 'vue'
export interface Memory {
  total: number
  used: number
}
interface Device {
  index: number
  name?: string
  memory?: Memory
  utilization?: number
  watts?: number
  temperature?: number
}

export const deviceSnapshot = shallowRef<{ memory: Memory | null; gpus: Device[] }>()
