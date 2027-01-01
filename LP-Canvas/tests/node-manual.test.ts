import test from 'node:test'
import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { handbook, renderManual } from '../tools/node-manual.ts'
import { offline } from '../src/flow/graph.ts'
import { groups } from '../src/flow/visual.ts'
import { label } from '../src/flow/labels.ts'
import { acceptsField } from '../src/flow/modules.ts'

const path = new URL('../' + handbook, import.meta.url)
const manual = readFileSync(path, 'utf8').replace(/\r\n/g, '\n')
const sections = new Map(
  [...manual.matchAll(/^<!-- lp:auto ([\w-]+) -->\n([\s\S]*?)^<!-- lp:end -->$/gm)].map((m) => [
    m[1],
    m[2],
  ]),
)
const specs = offline.capabilities.nodes
const catalogs = Object.values(offline.catalogs)
const keys = new Set(catalogs.flatMap((c) => Object.keys(c.fields)))
const hidden = [
  'schema_version',
  'variant',
  'architecture',
  'data.subsets',
  'lora.groups',
  'output.directory',
]
const record = (k: string) => '| `' + k + '` |'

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
    assert.ok(sections.get(kind)!.includes('| ' + label(key) + ' ' + record(key)), key)
    for (const choice of field.choices) assert.ok(hits[0].includes('`' + choice + '`'), key)
  }
})

test('every node is reachable, all anchors and local links resolve and all module inputs are linked', () => {
  const ids = [...manual.matchAll(/<a id="([^"]+)"><\/a>/g)].map((m) => m[1])
  assert.equal(new Set(ids).size, ids.length)
  for (const [, dest] of manual.matchAll(/\]\(([^)]+)\)/g)) {
    if (dest.startsWith('#')) assert.ok(ids.includes(dest.slice(1)), dest)
    else assert.ok(existsSync(new URL(dest, path)), dest)
  }
  for (const [kind, n] of Object.entries(specs)) {
    assert.ok(sections.get('index')!.includes('[' + n.title + '](#node-' + kind + ')'))
    const part = sections.get(kind)!
    for (const p of n.inputs) {
      assert.ok(part.includes(p.label), kind + ' ' + p.id)
      if (p.module) assert.ok(part.includes('(#node-' + p.id + ')'))
    }
    for (const p of n.outputs) assert.ok(part.includes('输出「' + p.label + '」'), kind + ' ' + p.id)
  }
})

test('synchronization repairs stale tables, preserves prose, rejects missing and misplaced markers', () => {
  const written = manual.replace('## 第一次训练', '## 第一次训练\n\n保留这一段自定义说明。')
  const stale = written.replace(record('training.loss'), '| outdated |')
  assert.notEqual(stale, written)
  assert.equal(renderManual(stale), written)
  assert.equal(renderManual(written.replaceAll('\n', '\r\n')), written)
  assert.throws(() => renderManual(written.replace('<!-- lp:end -->', '')))
  assert.throws(() => renderManual(written.replace('<!-- lp:auto caption -->', '<!-- lp:auto augment -->')))
  assert.throws(() => renderManual(written.replace('### 编码缓存', '### 无效标题')))
})
