import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { withPage } from './with-engine.mjs'
import { example, newBlock, link } from '../src/flow/graph.ts'
import { http } from './flows.mjs'
import { label } from '../src/flow/labels.ts'
import { intervals } from '../src/flow/intervals.ts'
import { autoCheckpointKey, checkpointKey } from '../src/flow/checkpointMode.ts'
import { minCardWidth } from '../src/flow/dimensions.ts'
import { manualSections } from './node-manual.ts'
const manual = await readFile('docs/用户节点手册.md', 'utf8')
// Read the same tables that ship with Canvas. The appendix lists service-owned fields.
const appendix = manualSections(manual).sections.get('internal')?.body
assert.ok(appendix, '缺少服务、连线和旧配置字段')
const columns = (text) =>
  new Map(
    [...text.matchAll(/^\| ([^|]+) \| `([\w.]+)` \| ([^|]+) \|/gm)].map(([, name, key, initial]) => [
      key,
      { name, initial },
    ]),
  )
const rows = columns(manual)
const hidden = columns(appendix)
// Capture the same identity, value and choices across the inspector and each page
// of the classic form. Prefixes keep controls of repeated nodes independent.
function readFields(fields) {
  return fields.map((row) => {
    const key = row.dataset.parameter
    const prefix = row.id.slice(0, -(key.length + 6))
    const inp = document.getElementById(prefix + 'in-' + key)
    const role = key === 'data.validation_only' ? inp?.querySelector('[aria-label="仅用于验证"]') : null
    const modes = inp?.querySelector('.slider-mode')
    return {
      key,
      name: row.querySelector('label').textContent.trim(),
      value:
        modes?.querySelector('[aria-pressed=true]')?.value ??
        role?.getAttribute('aria-pressed') ??
        inp?.getAttribute('aria-checked') ??
        inp?.value ??
        '',
      detail: row.querySelector('.field-head [aria-expanded]')?.title?.split('\n')[0],
      required: !!row.querySelector('.mandatory'),
      choices: modes
        ? [...modes.querySelectorAll('button')].map((b) => b.value)
        : inp?.options
          ? [...inp.options].map((o) => o.value)
          : [],
    }
  })
}
const visible = new Set()
await withPage(async (page, server) => {
  const { api } = await http(server)
  const cap = await api('/capabilities')
  const kinds = Object.keys(cap.nodes)
  // Fit one instance of every type above the detailed-card zoom threshold.
  // Adding a row to the catalog must not turn the entire fixture into an overview.
  const columns = 8
  const rowPitch = 425
  const height = Math.max(1550, Math.ceil(Math.ceil(kinds.length / columns) * rowPitch * 0.55) + 200)
  await page.setViewportSize({ width: 2270, height })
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
      n.x = (i % columns) * 310
      n.y = Math.floor(i / columns) * rowPitch
      n.card_width = minCardWidth(n)
      n.params = {}
      if (n.kind === 'model') n.params['components.base_model'] = base_model
      if (n.kind === 'adapter') n.params['components.adapter'] = adapter
      if (['subset', 'augment'].includes(n.kind)) n.params['data.mask_directory'] = '@data/manual-mask'
    }
    w.edges.push(
      ...['runtime', 'optimizer'].map((k) => link(k, 'train', k)),
      link('train', 'sample', 'sample'),
      link('train', 'checkpoint', 'checkpoint'),
    )
    await page.evaluate((w) => localStorage.setItem('qa-flow', JSON.stringify(w)), w)
    await page.reload()
    await page.locator('.connection i.lit').waitFor()
    await page.locator('button[title="适应视图 (F)"]').click()
    await page.locator('.block [data-param]').first().waitFor({ state: 'visible' })
    assert.equal(await page.locator('article.block[data-node]').count(), kinds.length)
    const issues = await page.locator('article.block[data-node]').evaluateAll((cards) => {
      const problems = []
      for (const card of cards) {
        const name = card.dataset.node
        const fields = [...card.querySelectorAll('.properties,.train-meta,.observer')].map((el) =>
          el.getBoundingClientRect(),
        )
        for (const pin of card.querySelectorAll('.pin:not(.part) span')) {
          const box = pin.getBoundingClientRect()
          if (
            fields.some(
              (f) =>
                box.left < f.right && box.right > f.left && box.bottom > f.top + 0.5 && box.top < f.bottom,
            )
          )
            problems.push(name + ' port ' + pin.textContent)
        }
        for (const el of card.querySelectorAll(
          'header strong,.prop > label,.prop[role=switch] > span,.parameter-mode button,.details-toggle',
        )) {
          if (el.clientWidth && el.scrollWidth > el.clientWidth + 1)
            problems.push(name + ' clipped ' + el.innerText)
        }
      }
      return problems
    })
    assert.deepEqual(issues, [], base_model + '/' + adapter)
    if (!visible.size) {
      // The overview uses larger titles. Check every built-in name at minimum card width.
      const compact = page.locator('article.block.compact')
      for (let i = 0; i < 5 && !(await compact.count()); i++)
        await page.locator('.tools [aria-label="缩小"]').click()
      assert.equal(await compact.count(), kinds.length)
      const clipped = await compact
        .locator('header strong')
        .evaluateAll((titles) =>
          titles
            .filter((t) => t.scrollWidth > t.clientWidth + 1 || t.scrollHeight > t.clientHeight + 1)
            .map((t) => t.textContent),
        )
      assert.deepEqual(clipped, [])
      await page.locator('button[title="适应视图 (F)"]').click()
      await page.locator('.block [data-param]').first().waitFor()
    }
    const reference = new Map()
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
      const extra = page.getByRole('button', { name: '展开更多参数', exact: true })
      if (await extra.isVisible()) await extra.click()
      const inspect = () => page.locator('.field[id^=field-]').evaluateAll(readFields)
      const lines = await inspect()
      if (lines.length) reference.set(kind, lines.slice())
      if (['subset', 'augment'].includes(kind)) {
        assert.ok(lines.some((l) => l.key === 'data.mask_invert'))
        assert.ok(lines.some((l) => l.key === 'data.mask_floor'))
        await page
          .locator('.inspector [data-parameter="data.mask_directory"] [title="解除本字段绑定"]')
          .click()
        const plain = await inspect()
        assert.ok(!plain.some((l) => ['data.mask_invert', 'data.mask_floor'].includes(l.key)))
        lines.push(...plain.filter((l) => l.key === 'data.alpha_mask'))
        await page.keyboard.press('Control+z')
        assert.deepEqual(await inspect(), reference.get(kind))
      }
      if (lines.some((l) => l.key === 'data.repeats')) {
        await page.locator('.inspector .mixture-mode').getByText('配比', { exact: true }).click()
        const withShares = await inspect()
        assert.ok(!withShares.some((l) => l.key === 'data.repeats'))
        lines.push(...withShares.filter((l) => l.key === 'data.sampling_share'))
        await page.keyboard.press('Control+z')
        assert.deepEqual(await inspect(), reference.get(kind))
      }
      if (kind === 'slider') {
        const protect = page.locator('.inspector [id="in-data.slider_protect"]')
        const weight = 'data.slider_protect_weight'
        assert.ok(!lines.some((l) => l.key === weight))
        await protect.fill('green tree')
        await protect.blur()
        const guarded = (await inspect()).filter((l) => l.key === weight)
        assert.equal(guarded.length, 1)
        lines.push(...guarded)
        await protect.fill('')
        await protect.blur()
        assert.deepEqual(await inspect(), reference.get(kind))
        const mode = page.locator('.inspector .slider-mode')
        const dirs = ['data.slider_negative_dir', 'data.slider_positive_dir']
        const text = [
          'data.slider_negative',
          'data.slider_positive',
          'data.slider_steps',
          'data.slider_guidance',
        ]
        assert.ok(dirs.every((k) => lines.some((l) => l.key === k)))
        assert.ok(!lines.some((l) => text.includes(l.key)))
        await mode.getByRole('button', { name: '文本方向' }).click()
        const other = await inspect()
        assert.equal(other.find((l) => l.key === 'data.slider_mode').value, 'text')
        assert.ok(!other.some((l) => dirs.includes(l.key)))
        lines.push(...other.filter((l) => text.includes(l.key)))
        await page.keyboard.press('Control+z')
        assert.deepEqual(await inspect(), reference.get(kind))
      }
      if (kind === 'optimizer') {
        const select = page.locator('.inspector [id="in-training.optimizer"]')
        const precision = ['training.muon_momentum_precision', 'training.muon_orthogonalization_precision']
        if (scoped.fields['training.optimizer'].default !== 'muon') {
          assert.ok(!lines.some((l) => precision.includes(l.key)))
          await select.selectOption('muon')
          const options = (await inspect()).filter((l) => precision.includes(l.key))
          assert.equal(options.length, precision.length)
          lines.push(...options)
          await page.keyboard.press('Control+z')
          assert.deepEqual(await inspect(), reference.get(kind))
        }
        const others = ['adafactor', 'prodigy']
        if (scoped.fields['training.optimizer'].default !== 'adamw') others.push('adamw')
        for (const name of others) {
          const prefix = 'training.' + name + '_'
          assert.ok(!lines.some((l) => l.key.startsWith(prefix)))
          await select.selectOption(name)
          const other = await inspect()
          if (name === 'adamw') {
            assert.ok(other.some((l) => l.key === 'training.adamw_update'))
            assert.ok(!other.some((l) => precision.includes(l.key)))
          }
          lines.push(...other.filter((l) => l.key.startsWith(prefix)))
          if (name === 'prodigy') {
            const rate = other.find((l) => l.key === 'training.learning_rate')
            assert.equal(rate.name, '学习率倍率')
            assert.equal(rate.value, '1')
            assert.match(rate.detail, /默认值 1/)
          }
          await page.keyboard.press('Control+z')
          assert.deepEqual(await inspect(), reference.get(kind))
        }
      }
      if (kind === 'train' || kind === 'train_stage') {
        const mode = page.locator('.inspector .duration-mode')
        assert.equal(
          lines.some((l) => l.key === 'training.max_epochs'),
          false,
        )
        await mode.getByRole('button', { name: '按轮次设置' }).click()
        const other = await inspect()
        assert.equal(
          other.some((l) => l.key === 'training.max_steps'),
          false,
        )
        lines.push(...other.filter((l) => l.key === 'training.max_epochs'))
        await mode.getByRole('button', { name: '按步数设置' }).click()
      }
      if (['dataset', 'buckets'].includes(kind)) {
        const mode = page.locator('.inspector .size-mode')
        assert.equal(
          lines.some((l) => l.key === 'data.megapixels'),
          false,
        )
        await mode.getByRole('button', { name: '按MP设置' }).click()
        const other = await inspect()
        assert.equal(
          other.some((l) => l.key === 'data.resolution'),
          false,
        )
        lines.push(...other.filter((l) => l.key === 'data.megapixels'))
        await mode.getByRole('button', { name: '按多分辨率设置' }).click()
        const multi = await inspect()
        assert.ok(!multi.some((l) => ['data.resolution', 'data.megapixels'].includes(l.key)))
        lines.push(...multi.filter((l) => l.key === 'data.resolutions'))
        await mode.getByRole('button', { name: '按分辨率设置' }).click()
      }
      const warmup = page.locator('.inspector .warmup-mode')
      if (lines.some((l) => l.key === 'training.warmup_steps')) {
        await warmup.getByRole('button', { name: '按比例设置' }).click()
        const other = await inspect()
        assert.ok(!other.some((l) => l.key === 'training.warmup_steps'))
        lines.push(...other.filter((l) => l.key === 'training.warmup_ratio'))
        await page.keyboard.press('Control+z')
      }
      const interval = intervals.find((pair) => pair.kind === kind)
      const singleMode = interval && !lines.some((l) => l.key === interval.epochs)
      if (singleMode) {
        const mode = page.locator('.inspector .interval-mode')
        assert.equal(await mode.locator('[aria-pressed=true]').innerText(), '步数')
        await mode.getByRole('button', { name: '同时' }).click()
        const second = (await inspect()).find((l) => l.key === interval.epochs)
        assert.equal(second.value, '1')
        assert.match(second.detail, /默认值 0（关闭）/)
        lines.push(second)
        await page.keyboard.press('Control+z')
        assert.deepEqual(await inspect(), reference.get(kind))
      }
      const expected = Object.entries(scoped.fields)
        .filter(
          ([key, f]) =>
            !hidden.has(key) &&
            !(kind === 'adapter' && key === 'lora.dora') &&
            !(kind === 'runtime' && key === autoCheckpointKey) &&
            (!key.startsWith('runtime.lokr_') || adapter === 'lokr') &&
            (!(key.startsWith('runtime.lora_') || key === 'runtime.ffn_chunk_rows') ||
              adapter === 'lora') &&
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
      for (const { key, name, value, choices, required, detail } of lines) {
        assert.ok(
          detail?.startsWith((required ? '必填' : '选填') + ' · 默认值 ') && !detail.endsWith('默认值 '),
          key,
        )
        const names = rows.get(key).name.split(' · ')
        assert.equal(names.at(-1), label(key), key)
        if (kind === 'new_lora' && key === 'lora.dora') {
          assert.equal(name, label('components.adapter'))
          assert.equal(value, 'lora')
          assert.deepEqual(choices, ['lora', 'dora'])
          assert.equal(scoped.fields[key].default, false)
          edits.add(key)
          visible.add(key)
          continue
        }
        assert.ok(names.includes(name), key + ' ' + name)
        if (kind === 'layer_group' && ['lora.rank', 'lora.alpha', 'training.learning_rate'].includes(key)) {
          assert.equal(value, '', key)
          continue
        }
        const f = scoped.fields[key]
        if (kind === 'adapter' && key === 'components.adapter') {
          assert.equal(value, adapter)
          assert.deepEqual(choices, ['lora', 'dora', 'lokr', 'loha', 'boft'])
          assert.deepEqual(f.choices, ['lora', 'lokr', 'loha', 'boft'])
          if (adapter === 'lora') {
            assert.equal(scoped.fields['lora.dora'].default, false)
            edits.add('lora.dora')
            visible.add('lora.dora')
          }
          edits.add(key)
          visible.add(key)
          continue
        }
        // This fixture clears all parameters. The legacy omission default is true,
        // but the output switch cannot be active while the task has no EMA window.
        if (key === 'output.export_ema') {
          assert.equal(f.default, true)
          assert.ok(await page.locator('[id="in-output.export_ema"]').isDisabled())
        }
        // This single mode selector writes two native booleans. Check both catalog
        // defaults and all choices instead of expecting a second, duplicate switch.
        if (kind === 'runtime' && key === checkpointKey) {
          assert.equal(value, 'auto')
          assert.deepEqual(choices, ['auto', 'true', 'false'])
          for (const [field, expected] of [
            [checkpointKey, true],
            [autoCheckpointKey, false],
          ]) {
            assert.equal(scoped.fields[field].default, expected)
            assert.ok(rows.get(field).initial.includes(expected ? '开启' : '关闭'))
            assert.equal(rows.get(field).name.split(' · ').at(-1), label(field))
            edits.add(field)
            visible.add(field)
          }
          continue
        }
        const following =
          (kind === 'runtime' &&
            ['runtime.compute_mode', 'runtime.kernel_mode', 'runtime.adaptive_cache'].includes(key)) ||
          (kind === 'train_stage' && key === 'training.schedule')
        const shownValue =
          following ||
          (kind === 'train_stage' && ['training.learning_rate', 'training.warmup_steps'].includes(key))
            ? ''
            : key === 'data.slider_mode'
              ? 'paired'
              : key === 'output.export_ema'
                ? false
                : key === 'training.max_epochs' ||
                    key === 'data.sampling_share' ||
                    (singleMode && key === interval.epochs)
                  ? 1
                  : f.default
        assert.equal(
          value,
          Array.isArray(shownValue)
            ? shownValue.join(key === 'data.resolutions' ? ' ' : '\n')
            : String(shownValue),
          kind + '/' + key,
        )
        assert.deepEqual(
          choices,
          [
            ...(following ? [''] : []),
            ...(following && key === 'runtime.adaptive_cache' ? ['true', 'false'] : []),
            ...f.choices.filter((v) => key !== 'data.slider_mode' || v !== 'off').map(String),
          ],
          key,
        )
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
    const inline = await page.locator('.block [data-param]').evaluateAll((rows) =>
      rows.map((row) => {
        // The budget row includes a batch-edit selector and the native GiB input.
        const preset = row.querySelector('.vram-select')
        const role = row.querySelector('.validation-mode [aria-label="仅用于验证"]')
        const modes = row.querySelector('.slider-mode')
        const input =
          preset || row.dataset.param === 'lora.up_lr_ratio'
            ? row.querySelector('input')
            : row.querySelector('input:not([type=hidden]),select,button:not([aria-pressed])')
        const kind = row.closest('[data-node]').dataset.node
        return {
          kind,
          key: row.dataset.param,
          preset: preset?.value,
          placeholder: input?.placeholder,
          value:
            modes?.querySelector('[aria-pressed=true]')?.value ??
            role?.getAttribute('aria-pressed') ??
            input?.getAttribute('aria-checked') ??
            input?.value,
          choices: modes
            ? [...modes.querySelectorAll('button')].map((b) => b.value)
            : input?.options
              ? [...input.options].map((o) => o.value)
              : [],
          linked: row.classList.contains('provided'),
          picker: !role && input?.tagName === 'BUTTON' && !input.hasAttribute('aria-checked'),
        }
      }),
    )
    assert.ok(inline.length > 40)
    for (const ctrl of inline) {
      assert.notEqual(ctrl.value, undefined, ctrl.kind + '/' + ctrl.key)
      if (ctrl.linked) continue
      if (ctrl.kind === 'runtime' && ctrl.key === 'runtime.vram_budget_gib')
        assert.equal(ctrl.preset, 'auto')
      const expected = reference.get(ctrl.kind)?.find((f) => f.key === ctrl.key)
      assert.ok(expected, ctrl.kind + '/' + ctrl.key)
      if (ctrl.key === 'data.bucket_step' && expected.value === '0') {
        assert.equal(ctrl.value, '')
        assert.equal(ctrl.placeholder, '自动')
      } else if (!ctrl.picker) assert.equal(ctrl.value, expected.value, ctrl.kind + '/' + ctrl.key)
      assert.deepEqual(ctrl.choices, expected.choices, ctrl.key)
    }
    await page.getByRole('button', { name: '展开训练面板', exact: true }).click()
    const form = page.locator('.training-panel')
    await form.getByLabel('参数范围').selectOption('true')
    await form.getByRole('button', { name: '全部参数', exact: true }).click()
    const next = form.getByRole('button', { name: '下一页参数', exact: true })
    for (;;) {
      const sections = form.locator('.training-section')
      for (const node of await sections.all()) {
        const kind = await node.getAttribute('data-section')
        const values = await node.locator('[data-parameter]').evaluateAll(readFields)
        assert.deepEqual(values, reference.get(kind), base_model + '/' + adapter + '/' + kind)
        reference.delete(kind)
      }
      if (!(await next.count()) || (await next.isDisabled())) break
      await next.click()
    }
    assert.deepEqual([...reference.keys()], [])
    console.log(
      'PASS inspector, cards, training panel',
      base_model,
      adapter,
      kinds.length,
      edits.size,
      controls,
      inline.length,
    )
  }
  assert.deepEqual([...visible].sort(), [...rows.keys()].filter((k) => !hidden.has(k)).sort())
  assert.equal((await api('/runs')).total, 0)
  console.log(
    'PASS actual field names, values, choices and mixed module/compact owners. No training submitted.',
  )
})
