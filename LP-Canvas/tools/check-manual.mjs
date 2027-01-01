import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { withPage } from './with-engine.mjs'
import { example, newBlock, link } from '../src/flow/graph.ts'
import { http } from './flows.mjs'
import { label } from '../src/flow/labels.ts'
const manual = await readFile('docs/用户节点手册.md', 'utf8')
// Read the same tables that ship with Canvas. The appendix lists service-owned fields.
const appendix = manual.split('<!-- lp:auto internal -->')[1].split('<!-- lp:end -->')[0]
const columns = (text) =>
  new Map(
    [...text.matchAll(/^\| ([^|]+) \| `([\w.]+)` \| ([^|]+) \|/gm)].map(([, name, key, initial]) => [
      key,
      { name, initial },
    ]),
  )
const rows = columns(manual)
const hidden = columns(appendix)
const visible = new Set()
await withPage(async (page, server) => {
  const { api } = await http(server)
  const cap = await api('/capabilities')
  const kinds = Object.keys(cap.nodes)
  await page.setViewportSize({ width: 2270, height: 1550 })
  await page.addInitScript(() => {
    const w = localStorage.getItem('qa-flow')
    if (w) localStorage.setItem('lp.canvas.workflow.v1', w)
  })
  // Add one instance of every node without binding any user directories.
  // The compact nodes and the unconnected modules must show the same defaults.
  for (const { base_model, adapter } of cap.components.compatibility) {
    const lora = await api('/catalog?' + new URLSearchParams({ base_model, adapter: 'lora' }))
    const cat = await api('/catalog?' + new URLSearchParams({ base_model, adapter }))
    const w = example()
    for (const kind of kinds)
      if (!w.nodes.some((n) => n.kind === kind)) w.nodes.push(newBlock(kind, 0, 0, {}, kind))
    for (const [i, n] of w.nodes.entries()) {
      n.x = (i % 6) * 310
      n.y = Math.floor(i / 6) * 425
      n.params = {}
      if (n.kind === 'model') n.params['components.base_model'] = base_model
      if (n.kind === 'adapter') n.params['components.adapter'] = adapter
    }
    w.edges.push(...['runtime', 'optimizer', 'sample'].map((k) => link(k, 'train', k)))
    await page.evaluate((w) => localStorage.setItem('qa-flow', JSON.stringify(w)), w)
    await page.reload()
    await page.locator('.connection i.lit').waitFor()
    await page.locator('button[title="适应视图 (F)"]').click()
    assert.equal(await page.locator('article.block[data-node]').count(), kinds.length)
    const edits = new Set()
    let controls = 0
    for (const kind of kinds) {
      const spec = cap.nodes[kind]
      const scoped =
        ['new_lora', 'layer_group'].includes(kind) || spec.module?.host === 'new_lora' ? lora : cat
      await page
        .locator('[data-node="' + kind + '"] header strong')
        .first()
        .click()
      assert.equal(await page.getByLabel('重命名节点').inputValue(), spec.title, kind)
      const readFields = () =>
        page.locator('.field[id^=field-]').evaluateAll((fields) =>
          fields.map((row) => {
            const key = row.id.slice(6)
            const inp = document.getElementById('in-' + key)
            return {
              key,
              name: row.querySelector('label').textContent.trim(),
              value: inp?.getAttribute('aria-checked') ?? inp?.value ?? '',
              choices: inp?.options ? [...inp.options].map((o) => o.value) : [],
            }
          }),
        )
      const lines = await readFields()
      if (['dataset', 'buckets'].includes(kind)) {
        const mode = page.locator('.inspector .size-mode')
        assert.equal(
          lines.some((l) => l.key === 'data.megapixels'),
          false,
        )
        await mode.getByRole('button', { name: '按MP设置' }).click()
        const other = await readFields()
        assert.equal(
          other.some((l) => l.key === 'data.resolution'),
          false,
        )
        lines.push(...other.filter((l) => l.key === 'data.megapixels'))
        await mode.getByRole('button', { name: '按分辨率设置' }).click()
      }
      const expected = Object.entries(scoped.fields)
        .filter(
          ([key, f]) =>
            !hidden.has(key) &&
            (kind === 'new_lora'
              ? key.startsWith('lora.')
              : spec.fields
                ? spec.fields.includes(key)
                : spec.module
                  ? spec.module.fields.includes(key)
                  : f.owner === kind),
        )
        .map((x) => x[0])
      assert.deepEqual(lines.map((l) => l.key).sort(), expected.sort(), kind)
      for (const { key, name, value, choices } of lines) {
        assert.equal(name, label(key))
        if (kind === 'layer_group' && ['lora.rank', 'lora.alpha', 'training.learning_rate'].includes(key)) {
          assert.equal(value, '', key)
          continue
        }
        assert.equal(rows.get(key)?.name, name, key)
        const f = scoped.fields[key]
        assert.equal(
          value,
          Array.isArray(f.default) ? f.default.join('\n') : String(f.default),
          kind + '/' + key,
        )
        assert.deepEqual(choices, f.choices.map(String), key)
        if (!key.startsWith('components.')) {
          const documented = rows.get(key).initial
          const shown =
            f.default === ''
              ? '留空'
              : Array.isArray(f.default)
                ? f.default.length
                  ? JSON.stringify(f.default)
                  : '空列表'
                : typeof f.default === 'boolean'
                  ? f.default
                    ? '开启'
                    : '关闭'
                  : String(f.default)
          assert.ok(documented.includes(shown), key + ' ' + documented)
        }
        edits.add(key)
        visible.add(key)
        controls++
      }
    }
    console.log('PASS inspector', base_model, adapter, kinds.length, edits.size, controls)
  }
  assert.deepEqual([...visible].sort(), [...rows.keys()].filter((k) => !hidden.has(k)).sort())
  assert.equal((await api('/runs')).total, 0)
  console.log(
    'PASS actual field names, values, choices and mixed module/compact owners. No training submitted.',
  )
})
