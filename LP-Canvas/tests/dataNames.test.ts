import assert from 'node:assert/strict'
import test from 'node:test'
import { example, offline, readWorkflow } from '../src/flow/graph.ts'
import { alignDataNames, dataIssue } from '../src/flow/dataNames.ts'
import { label, megapixels } from '../src/flow/labels.ts'

test('v1 dataset wiring and user labels survive terminology changes', () => {
  const w = example()
  const source = w.nodes.find((n) => n.kind === 'subset')!
  source.label = '我的数据子集'
  source.params = { 'data.caption_format': 'fixed', 'data.fixed_caption': '老电影字幕' }
  w.nodes.find((n) => n.kind === 'dataset')!.params = { 'data.resolution': 1024, 'data.buckets': true }
  assert.deepEqual(readWorkflow(JSON.stringify(w)), w)
  assert.equal(label('data.caption_extension'), '标签文件扩展名')
  assert.equal(label('data.suffix'), '文本标签后缀')
  assert.equal(label('data.caption_format'), '文本标签格式')
  assert.equal(label('data.caption_dropout'), '文本标签丢弃率')
})

test('a running older service keeps its own capabilities, limits and defaults', () => {
  const live = structuredClone(offline)
  const nodes = live.capabilities.nodes
  delete nodes.caption
  nodes.subset.inputs = []
  nodes.subset.title = '数据子集'
  nodes.dataset.title = '数据集'
  nodes.dataset.inputs[0].label = '数据子集'
  nodes.preview.inputs[0].label = '数据集'
  const fields = Object.values(live.catalogs)[0].fields
  fields['data.caption_extension'].default = '.caption'
  fields['data.caption_extension'].detail = '同名字幕的文件扩展名'
  fields['data.resolution'].maximum = 4096
  alignDataNames(live, offline)
  assert.equal(nodes.subset.title, '数据集')
  assert.equal(nodes.dataset.title, '数据集处理')
  assert.equal(nodes.dataset.inputs[0].label, '数据集')
  assert.equal(nodes.preview.inputs[0].label, '训练数据')
  assert.equal(nodes.caption, undefined)
  assert.deepEqual(nodes.subset.inputs, [])
  assert.equal(fields['data.caption_extension'].default, '.caption')
  assert.match(fields['data.caption_extension'].detail, /文本标签/)
  assert.equal(fields['data.resolution'].maximum, 4096)
})

test('only service text changes, paths and the two different input ports stay distinct', () => {
  const path = 'D:/我的字幕/数据子集/字幕.png'
  assert.equal(dataIssue('图片缺少同名 .txt 字幕 ' + path), '图片缺少同名 .txt 文本标签文件 ' + path)
  assert.equal(dataIssue('请连接数据集', 'subset'), '请连接数据集')
  assert.equal(dataIssue('请连接数据子集', 'subset'), '请连接数据集')
  assert.match(dataIssue('请连接数据集', 'data'), /数据集处理/)
  assert.match(dataIssue('请连接训练数据', 'data'), /数据集处理/)
  assert.equal(dataIssue('训练目录 ' + path), '训练目录 ' + path)
})

test('megapixels use decimal units and the real width and height for previews', () => {
  assert.equal(megapixels(1024), '1.05 MP')
  assert.equal(megapixels(1040), '1.08 MP')
  assert.equal(megapixels(128), '0.016 MP')
  assert.equal(megapixels(128, 112), '0.014 MP')
  assert.equal(megapixels(64), '0.004 MP')
  assert.equal(megapixels(16), '0.0003 MP')
  assert.equal(megapixels(NaN), '—')
})
