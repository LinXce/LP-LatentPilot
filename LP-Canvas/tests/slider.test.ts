import { strict as assert } from 'node:assert'
import test from 'node:test'
import { templates, availableTemplates } from '../src/flow/templates.ts'
import {
  offline,
  node,
  upstream,
  example,
  connect,
  newBlock,
  readWorkflow,
  selection,
  resetOverride,
} from '../src/flow/graph.ts'
import { updateMode, enabled } from '../src/flow/conditional.ts'
import { hints } from '../src/flow/hints.ts'
import { bindingIssue } from '../src/flow/valueLinks.ts'
import {
  sliderMode,
  sliderTarget,
  sliderIssues,
  sliderKeys,
  swapSlider,
  pairedFields,
  textFields,
  textOptions,
} from '../src/flow/slider.ts'
const specs = offline.capabilities.nodes
const sliders = templates.filter((t) => t.start?.purpose === 'Slider LoRA')
const fields = offline.catalogs['moss_image_base/lora'].fields
test('an optional protection prompt is shared between directions, with a conditional multiplier', () => {
  const prompt = 'data.slider_protect'
  const weight = 'data.slider_protect_weight'
  const endpoints = {
    [sliderMode]: 'text',
    [sliderTarget]: 'sky',
    [textFields[0]]: 'blue',
    [textFields[1]]: 'pink',
  }
  assert.equal(enabled(weight, endpoints), false)
  assert.equal(enabled(weight, { ...endpoints, [prompt]: ' ' }), false)
  const guarded = { ...endpoints, [prompt]: 'tree', [weight]: 0.2 }
  assert.equal(enabled(weight, guarded), true)
  assert.deepEqual(sliderIssues(guarded), [])
  assert.equal(sliderIssues({ ...guarded, [prompt]: ' blue ' })[0].field, prompt)
  assert.equal(swapSlider(guarded)[prompt], 'tree')
  assert.equal(swapSlider(guarded)[weight], 0.2)
})
test('slider templates need explicit service support, use a single data source and never sample by default', () => {
  assert.equal(sliders.length, 4)
  assert.ok(
    !availableTemplates(offline.capabilities.features.filter((f) => f !== 'slider_lora')).some(
      (t) => t.start?.purpose === 'Slider LoRA',
    ),
  )
  for (const t of sliders) {
    const w = t.create()
    assert.deepEqual(readWorkflow(JSON.stringify(w)), w)
    assert.equal(selection(w)[1], 'lora')
    assert.equal(upstream(w).size, w.nodes.length)
    assert.equal(w.nodes.filter((n) => n.kind === 'slider').length, 1)
    assert.ok(!w.nodes.some((n) => n.kind === 'subset'))
    assert.equal(node(w, 'sample')!.params['sample.enabled'], false)
    assert.ok(node(w, 'prompts')!.params['sample.negative_prompt'])
    assert.equal(node(w, 'adapter')!.params['lora.rank'], 8)
    assert.equal(node(w, 'adapter')!.params['lora.alpha'], 8)
    assert.ok(
      w.edges.some(
        (e) => e.source === 'slider' && e.target === 'dataset' && e.port === 'subset' && e.out === 'subset',
      ),
    )
    assert.equal(node(w, 'slider')!.params[sliderMode], 'paired')
    assert.equal(resetOverride(sliderMode), 'paired')
  }
})
test('switching directions keeps each mode’s draft separate and never submits the hidden endpoint', () => {
  const [neg, pos] = pairedFields,
    [cold, warm] = textFields
  const initial = {
    [sliderMode]: 'paired',
    [neg]: 'data/cool',
    [pos]: 'data/warm',
    [sliderTarget]: 'subject',
    'data.slider_strength': 1.2,
  }
  assert.deepEqual(sliderKeys(initial), [sliderMode, neg, pos, sliderTarget])
  assert.deepEqual(sliderIssues(initial), [])
  assert.deepEqual(swapSlider(initial), { ...initial, [neg]: 'data/warm', [pos]: 'data/cool' })
  assert.deepEqual(swapSlider({ [neg]: 'cool' }), { [pos]: 'cool' })
  const toText = updateMode(initial, undefined, sliderMode, 'text', 'slider', fields)
  assert.deepEqual(toText.inactive, { [neg]: 'data/cool', [pos]: 'data/warm' })
  assert.deepEqual(
    sliderIssues(toText.params).map((v) => v.field),
    [cold, warm],
  )
  const text = {
    ...toText.params,
    [cold]: 'cold subject',
    [warm]: 'warm subject',
    'data.slider_steps': 4,
    'data.slider_guidance': 2,
  }
  assert.deepEqual(sliderIssues(text), [])
  assert.deepEqual(sliderKeys(text), [sliderMode, sliderTarget, cold, warm])
  assert.deepEqual(swapSlider(swapSlider(text)), text)
  assert.deepEqual(
    sliderIssues({ ...text, [warm]: ' cold subject ' }).map((v) => v.field),
    [warm],
  )
  for (const key of pairedFields) assert.ok(!enabled(key, text))
  for (const key of textOptions) assert.ok(enabled(key, text) && !enabled(key, initial))
  const pair = updateMode(text, toText.inactive, sliderMode, 'paired', 'slider', fields)
  assert.deepEqual(pair.params, initial)
  assert.deepEqual(
    updateMode(pair.params, pair.inactive, sliderMode, 'text', 'slider', fields).params,
    text,
  )
})
test('only common values can be shared across slider modes', () => {
  const w = sliders[0].create()
  const dst = node(w, 'slider')!
  const bind = (key: string) =>
    bindingIssue(w, newBlock('value', 0, 0, { [key]: 'sky' }, 'value'), dst, specs, fields)
  assert.equal(bind(sliderTarget), undefined)
  assert.match(bind(textFields[0])!, /文本方向/)
  dst.params[sliderMode] = 'text'
  assert.equal(bind(textFields[0]), undefined)
})
test('an ordinary dataset, LoKr, and image validation cannot silently compete with a Slider source', () => {
  const old = example()
  old.nodes.push(newBlock('slider', 0, 0, {}, 'slider'))
  const out = { node: 'slider', id: 'subset', side: 'out' } as const,
    into = { node: 'dataset', id: 'subset', side: 'in' } as const
  assert.throws(() => connect(old, out, into, specs), /单独/)
  const w = sliders[0].create()
  w.nodes.push(newBlock('subset', 0, 0, {}, 'another'))
  assert.throws(() => connect(w, { ...out, node: 'another' }, into, specs), /单独/)
  node(w, 'slider')!.params[sliderMode] = 'text'
  node(w, 'dataset')!.params['data.validation_split'] = 0.2
  node(w, 'adapter')!.params['components.adapter'] = 'lokr'
  const messages = (id: string) => hints(w, node(w, id)!, specs[id], fields)
  assert.ok(messages('train').some((v) => v.message.includes('需要 LoRA')))
  assert.ok(messages('dataset').some((v) => v.field === 'data.validation_split'))
  assert.deepEqual(
    messages('slider').map((v) => v.field),
    [sliderTarget, ...textFields],
  )
})
