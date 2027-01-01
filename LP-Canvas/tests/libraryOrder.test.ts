import assert from 'node:assert/strict'
import test from 'node:test'
import { ref } from 'vue'
import { decodeOrder, nextOrder, useLibraryOrder } from '../src/library/order'
import { useChoiceFilter } from '../src/library/choiceList'
import type { Kind } from '../src/library/state'

test('排序偏好只接受已知字段，名称默认正序，日期默认倒序', () => {
  for (const invalid of [null, '', 'access:asc', 'name:down', 'name', 'name:desc,updated']) {
    assert.equal(decodeOrder(invalid), 'updated:desc')
  }
  assert.equal(decodeOrder('accessed:asc'), 'accessed:asc')
  assert.equal(nextOrder('updated:desc', 'accessed'), 'accessed:desc')
  assert.equal(nextOrder('accessed:desc', 'accessed'), 'accessed:asc')
  assert.equal(nextOrder('updated:asc', 'name'), 'name:asc')
  assert.equal(nextOrder('name:asc', 'name'), 'name:desc')
  assert.equal(nextOrder('name:desc', 'updated'), 'updated:desc')
})

test('组内名称或单条路径独立匹配，筛选保留原始索引', () => {
  const rows = Array.from({ length: 19 }, (_, i) => ({
    name: '管线 ' + (i + 1),
    params: { 'model.root': '@disk/模型目录/' + i, 'model.search_dirs': ['@cache/替补/' + i] },
  }))
  const { query, choices } = useChoiceFilter(() => rows)
  const indices = () => choices.value.map((row) => row.i)
  query.value = '管线 １７'
  assert.deepEqual(indices(), [16])
  query.value = '模型目录\\17'
  assert.deepEqual(indices(), [17])
  query.value = '替补/13'
  assert.deepEqual(indices(), [13])
  query.value = '模型目录 替补'
  assert.deepEqual(indices(), [])
  query.value = ''
  assert.deepEqual(
    choices.value.map((row) => row.entry),
    rows,
  )
})

test('三个资源库各自保留排序，旧服务不启用新能力', () => {
  const kind = ref<Kind>('model')
  const supported = ref(true)
  const { order, sortBy } = useLibraryOrder(kind, supported)
  sortBy('name')
  kind.value = 'dataset'
  assert.equal(order.value, 'updated:desc')
  sortBy('accessed')
  kind.value = 'workflow'
  assert.equal(order.value, 'updated:desc')
  kind.value = 'model'
  assert.equal(order.value, 'name:asc')
  supported.value = false
  sortBy('name')
  assert.equal(order.value, 'updated:desc')
  supported.value = true
  assert.equal(order.value, 'name:asc')
  kind.value = 'dataset'
  assert.equal(order.value, 'accessed:desc')
})
