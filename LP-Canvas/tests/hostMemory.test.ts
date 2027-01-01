import test from 'node:test'
import assert from 'node:assert/strict'
import { hostConstraint } from '../src/ui/deviceSnapshot.ts'
const GiB = 2 ** 30
const physical = { total: 32 * GiB, used: 20 * GiB }
test('设备监控保留整机读数，仅在进程余量明显更小时补充提示', () => {
  assert.equal(hostConstraint(physical), undefined)
  assert.equal(hostConstraint({ ...physical, limit: 'commit', allocatable: 12 * GiB - 1 }), undefined)
  assert.equal(hostConstraint({ ...physical, limit: 'address', allocatable: -2 }), undefined)
  assert.match(
    hostConstraint({ ...physical, limit: 'commit', allocatable: 2.5 * GiB })!,
    /Windows.*2\.50 GiB/,
  )
  assert.match(hostConstraint({ ...physical, limit: 'address', allocatable: 0 })!, /地址空间.*0 MiB/)
  assert.match(
    hostConstraint({ ...physical, limit: 'cgroup', allocatable: 155 * 2 ** 20 })!,
    /Linux.*155 MiB/,
  )
  assert.match(hostConstraint({ ...physical, limit: 'unknown', allocatable: 0 })!, /无法读取/)
})
