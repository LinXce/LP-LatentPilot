import test from 'node:test'
import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { handbook, englishHandbook, manualSections, renderManual } from '../tools/node-manual.ts'
import { english } from '../src/i18n/english.ts'
import { withMessages, uiLocale } from '../src/i18n/core.ts'
import { offline } from '../src/flow/graph.ts'
import { groups } from '../src/flow/visual.ts'
import { label } from '../src/flow/labels.ts'
import { parameterCaption } from '../src/flow/parameterInfo.ts'
import { nodeSearch } from '../src/flow/nodeSearch.ts'
import { acceptsField } from '../src/flow/modules.ts'

const path = new URL('../' + handbook, import.meta.url)
const manual = readFileSync(path, 'utf8').replace(/\r\n/g, '\n')
const sections = new Map([...manualSections(manual).sections].map(([name, part]) => [name, part.body]))
const specs = offline.capabilities.nodes
const catalogs = Object.values(offline.catalogs)
const keys = new Set(catalogs.flatMap((c) => Object.keys(c.fields)))
const hidden = [
  'schema_version',
  'variant',
  'architecture',
  'data.subsets',
  'data.stages',
  'lora.groups',
  'training.stages',
  'output.directory',
]
function assertLocalOrWebLink(dest: string, base: URL) {
  const url = new URL(dest, base)
  if (url.protocol === 'https:') {
    assert.ok(url.hostname, dest)
    return
  }
  assert.equal(url.protocol, 'file:', dest)
  assert.ok(existsSync(url), dest)
}
const record = (k: string) => '| `' + k + '` |'

test('English and Chinese handbooks cover the same node fields, choices and navigation', () => {
  const url = new URL('../' + englishHandbook, import.meta.url)
  const source = readFileSync(url, 'utf8').replace(/\r\n/g, '\n')
  assert.ok(renderManual(source, 'en') === source, 'Run npm run docs:nodes')
  assert.throws(() => renderManual(source.replace('### Training task\n', '### Missing\n'), 'en'))
  assert.equal(uiLocale(), 'zh-CN')
  const headings = (text: string) => [...text.matchAll(/^(#+) /gm)].map((match) => match[1])
  assert.deepEqual(headings(source), headings(manual))
  const translated = withMessages('en', english, () => manualSections(source).sections)
  assert.deepEqual([...translated.keys()], [...sections.keys()])
  const fieldOrder = (value: string) =>
    [...value.matchAll(/^\| [^|]+ \| `([\w.]+)` \| /gm)].map((m) => m[1])
  for (const [key, part] of translated) {
    assert.deepEqual(fieldOrder(part.body), fieldOrder(sections.get(key)!), key)
    assert.doesNotMatch(part.body, /\p{Script=Han}/u)
  }
  const anchors = new Set(
    [...source.matchAll(/^#+ (.+)$/gm)].map(([, h]) =>
      h
        .toLowerCase()
        .replace(/[^\p{L}\p{N}_ -]/gu, '')
        .replaceAll(' ', '-'),
    ),
  )
  assert.equal(anchors.size, headings(source).length)
  for (const [, dest] of source.matchAll(/\]\(([^)]+)\)/g)) {
    if (dest.startsWith('#')) assert.ok(anchors.has(dest.slice(1)), dest)
    else assertLocalOrWebLink(dest, url)
  }
})

test('handbook is current and covers every editable and managed key exactly once', () => {
  assert.ok(renderManual(manual) === manual, 'Run npm run docs:nodes after updating the engine or UI')
  assert.deepEqual([...sections.keys()], ['index', ...groups.flatMap((g) => g.kinds), 'rules', 'internal'])
  const rows = manual.split('\n').filter((s) => /^\| [^|]+ \| `[\w.]+` \| /.test(s))
  assert.equal(rows.length, keys.size)
  for (const key of keys) {
    const hits = rows.filter((r) => r.split(' | ')[1] === '`' + key + '`')
    assert.equal(hits.length, 1, key)
    if (hidden.includes(key)) {
      assert.ok(sections.get('internal')!.includes(record(key)))
      continue
    }
    const field = catalogs.find((c) => Object.hasOwn(c.fields, key))!.fields[key]
    const kind =
      Object.keys(specs).find(
        (k) =>
          specs[k].module?.fields.includes(key) &&
          !specs[k].inputs.some((p) => p.module && specs[p.id].module?.fields.includes(key)),
      ) ?? field.owner
    assert.ok(acceptsField(kind, key, field.owner, specs[kind]))
    assert.ok(sections.get(kind)!.includes('| ' + parameterCaption(key) + ' ' + record(key)), key)
    assert.equal(parameterCaption(key).split(' · ').at(-1), label(key), key)
    for (const choice of field.choices) assert.ok(hits[0].includes('`' + choice + '`'), key)
  }
})

test('even plain text contains no generator markers, HTML or hidden reference definitions', () => {
  assert.doesNotMatch(manual, /<!--|<\/?a\b|<br\b|lp-(?:auto-|end-|catalog)|^\s*\[[^\]]+\]:/im)
  assert.ok(manual.includes('[返回节点索引](#节点索引)\n\n### 数据集\n'))
  assert.ok(manual.includes('[返回节点索引](#节点索引)\n\n### 训练加速\n'))
})

test('every node is reachable, all heading and local links resolve and all module inputs are linked', () => {
  const slug = (title: string) =>
    title
      .toLowerCase()
      .replace(/[^\p{L}\p{N}_ -]/gu, '')
      .replaceAll(' ', '-')
  const ids = [...manual.matchAll(/^#+ (.+)$/gm)].map((m) => slug(m[1]))
  const destination = (kind: string) => '(#' + slug(specs[kind].title.replaceAll(' / ', ' 与 ')) + ')'
  assert.equal(new Set(ids).size, ids.length)
  for (const [, dest] of manual.matchAll(/\]\(([^)]+)\)/g)) {
    if (dest.startsWith('#')) assert.ok(ids.includes(dest.slice(1)), dest)
    else assertLocalOrWebLink(dest, path)
  }
  for (const [kind, n] of Object.entries(specs)) {
    assert.ok(sections.get('index')!.includes('[' + n.title + ']' + destination(kind)))
    const part = sections.get(kind)!
    for (const p of n.inputs) {
      assert.ok(part.includes(p.label), kind + ' ' + p.id)
      if (p.module) assert.ok(part.includes(destination(p.id)))
    }
    for (const p of n.outputs) assert.ok(part.includes('输出「' + p.label + '」'), kind + ' ' + p.id)
  }
})

test('node finder recognizes the grouped headings and their original fields in the handbook', () => {
  const find = nodeSearch(offline)
  for (const [kind, title, key] of [
    ['subset', '数据集用途', 'data.validation_only'],
    ['dataset', '验证集来源', 'data.validation_split'],
    ['warmup', '学习率预热', 'training.warmup_ratio'],
    ['output', '权重保存间隔', 'training.save_every_epochs'],
    ['checkpoint', '检查点保存间隔', 'training.checkpoint_every'],
    ['sample', '采样间隔', 'sample.every_epochs'],
    ['state', '训练起点', 'resume.state'],
    ['train', '训练总量', 'training.max_epochs'],
  ]) {
    assert.equal(parameterCaption(key), title + ' · ' + label(key))
    assert.ok(find(kind, title) && find(kind, label(key)) && find(kind, key), kind)
  }
})
test('incomplete or misplaced sections cannot consume adjacent prose', () => {
  assert.throws(() => manualSections(manual.replace('同一字段在不同组合中只计一次。', '')))
  assert.throws(() => manualSections(manual.replace('`caption` · ', '`augment` · ')))
  assert.throws(() => manualSections(manual.replace('[返回节点索引](#节点索引)', '')))
  assert.throws(() => manualSections(manual.replace('| 字段含义 |', '| 未知 |')))
  assert.throws(() => manualSections(manual.replace('### 编码缓存', '### 无效标题')))
})

test('synchronization repairs stale tables and preserves prose without generating markup', () => {
  const written = manual
    .replace('## 第一次训练', '## 第一次训练\n\n保留这一段自定义说明。')
    .replace('### 训练加速\n', '### 训练加速\n\n保留这一段节点说明。\n')
  const stale = written.replace(record('training.loss'), '| outdated |')
  assert.notEqual(stale, written)
  assert.equal(renderManual(stale), written)
  assert.equal(renderManual(written.replaceAll('\n', '\r\n')), written)
  assert.throws(() => renderManual(written + '\n[lp-end-adapter]: #\n'), /遗留的生成标记/)
})
