import { tx, messageMap } from '../i18n/core.ts'
import { shallowRef } from 'vue'
export interface Memory {
  total: number
  used: number
  allocatable?: number
  limit?: 'commit' | 'address' | 'cgroup' | 'unknown'
}
export function hostConstraint(memory?: Memory | null) {
  if (!memory?.limit || memory.allocatable == null) return
  if (memory.limit === 'unknown') return tx('暂时无法读取进程内存限额，跳过额外缓存。')
  const room = memory.allocatable
  if (!Number.isSafeInteger(room) || room < 0 || memory.total - memory.used - room < 256 * 2 ** 20) return
  const names = messageMap({
    commit: 'Windows 提交上限',
    address: '进程地址空间',
    cgroup: 'Linux 内存组限额',
  })
  const title = names[memory.limit]
  if (!title) return
  const size = room < 2 ** 30 ? Math.floor(room / 2 ** 20) + ' MiB' : (room / 2 ** 30).toFixed(2) + ' GiB'
  return tx('受{0}{1}影响，当前进程可再申请约 {2}。', memory.limit === 'address' ? '' : ' ', title, size)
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
