import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync, readdirSync } from 'node:fs'
import { computed, ref } from 'vue'
import { readLocale, tx, uiLocale, type Locale, type Messages } from '../src/i18n/core.ts'
import { english, useEnglish } from '../src/i18n/english.ts'
import { engineMessage } from '../src/i18n/engine.ts'
import { displaySpecs, offline } from '../src/flow/catalog.ts'
import { purpose } from '../src/flow/nodeHelp.ts'
import { nodeSearch } from '../src/flow/nodeSearch.ts'
import {
  fieldExplanation,
  parameterCaption,
  requirementNote,
  editorDefault,
} from '../src/flow/parameterInfo.ts'
import { unitSearch } from '../src/flow/parameterUnits.ts'
import { availableTemplates } from '../src/flow/templates.ts'
import { display, inlineLabel, label } from '../src/flow/labels.ts'
import { exchange } from '../src/flow/documents.ts'
import { readWorkflow } from '../src/flow/graph.ts'
import { effective } from '../src/flow/modules.ts'
import { roots } from '../src/client.ts'
import { describeLocation, directoryId, resolved } from '../src/flow/resources.ts'
import { runningLine, type Sample } from '../src/run/queueHints.ts'

const lang = ref<Locale>('zh-CN')
useEnglish(() => lang.value)
const han = /[\p{Script=Han}]/u
const notTranslated = (value: string) => assert.doesNotMatch(value, han)
const specs = offline.capabilities.nodes

test('all domains have unique, nonempty English entries and keep every substitution', () => {
  const dir = new URL('../src/i18n/en/', import.meta.url)
  const slots = (s: string) => [...s.matchAll(/\{\d+\}/g)].map((m) => m[0]).sort()
  const entries = new Set<string>()
  for (const file of readdirSync(dir).filter((f) => f.endsWith('.json'))) {
    const messages: Messages = JSON.parse(readFileSync(new URL(file, dir), 'utf8'))
    for (const [key, translation] of Object.entries(messages)) {
      assert.ok(!entries.has(key), key)
      entries.add(key)
      assert.ok(translation.trim() && translation !== '-', key)
      assert.doesNotMatch(translation, han, key)
      assert.deepEqual(slots(translation), slots(key), key)
      assert.equal(english[key], translation, key)
    }
  }
  assert.equal(entries.size, Object.keys(english).length)
})

test('language switches affect existing views without changing the service catalog', () => {
  const initial = JSON.stringify(offline)
  lang.value = readLocale('unsupported')
  assert.equal(readLocale(null), 'zh-CN')
  assert.equal(readLocale('en'), 'en')
  const view = computed(() => displaySpecs(specs))
  const help = computed(() => purpose.train)
  const zh = help.value
  assert.equal(view.value, specs)
  assert.match(zh, han)
  lang.value = 'en'
  assert.equal(uiLocale(), 'en-US')
  notTranslated(help.value)
  const search = nodeSearch(offline)
  for (const [kind, spec] of Object.entries(view.value)) {
    notTranslated(spec.title)
    notTranslated(purpose[kind])
    assert.ok(search(kind, spec.title), kind)
    assert.ok(search(kind, specs[kind].title), kind)
    for (const side of ['inputs', 'outputs'] as const) {
      const ports = spec[side]
      assert.deepEqual(
        ports.map((p) => p.id),
        specs[kind][side].map((p) => p.id),
      )
      for (const p of ports) notTranslated(p.label)
    }
  }
  for (const catalog of Object.values(offline.catalogs)) {
    for (const [key, field] of Object.entries(catalog.fields)) {
      for (const value of [
        label(key),
        inlineLabel(key),
        parameterCaption(key),
        tx(field.detail),
        fieldExplanation(key, field),
        requirementNote(key) ?? '',
        ...field.choices.map((choice) => display(choice)),
      ])
        notTranslated(value)
    }
  }
  assert.ok(unitSearch('training.max_steps', 'epochs'))
  assert.ok(search('runtime', 'auto tune'))
  assert.ok(search('adapter', 'lora.rank'))
  lang.value = 'zh-CN'
  assert.equal(view.value, specs)
  assert.equal(help.value, zh)
  assert.equal(JSON.stringify(offline), initial)
})

test('switching languages preserves template settings, submission values and user-provided text', () => {
  const templates = () => availableTemplates(offline.capabilities.features, offline.catalogs)
  const defaults = () =>
    Object.values(offline.catalogs).flatMap((c) =>
      Object.entries(c.fields).map(([key, f]) => editorDefault(key, f)),
    )
  const settings = () =>
    templates().map((t) => {
      const w = t.create()
      return w.nodes.map((n) => [n.kind, n.params, n.inactive, effective(w, n)])
    })
  lang.value = 'zh-CN'
  const before = settings()
  const reset = defaults()
  const draft = templates()[0].create()
  draft.name = '训练任务'
  draft.nodes.find((n) => n.kind === 'prompts')!.params['sample.prompts'] = ['数据集', '草稿 / {1} $&']
  const raw = JSON.stringify(draft)
  const submission = () => exchange(readWorkflow(raw), offline.capabilities.engine_version)
  const a = submission()
  lang.value = 'en'
  assert.deepEqual(defaults(), reset)
  assert.deepEqual(settings(), before)
  for (const t of templates()) {
    for (const s of [t.group, t.summary, t.title, t.create().name]) notTranslated(s)
  }
  assert.equal(JSON.stringify(draft), raw)
  assert.deepEqual(submission(), a)
  assert.equal(display('我的模型'), '我的模型')
  lang.value = 'zh-CN'
  assert.deepEqual(submission(), a)
})

test('changing language keeps directory identity, moved paths and literal file names', () => {
  const old = roots.value
  try {
    const path = 'H:\\模型\\{0}\\项目'
    const original = '@data/原目录'
    const unresolved = '@unknown/数据集'
    roots.value = [
      {
        id: 'test',
        name: '训练',
        role: 'data',
        ref: '@data',
        available: false,
        path,
        relocated: { 原目录: '@data/数据集' },
      },
    ]
    lang.value = 'zh-CN'
    const before = [original, unresolved].map(directoryId)
    assert.equal(resolved(original), '已丢失 · ' + path + '\\数据集')
    lang.value = 'en'
    assert.deepEqual([original, unresolved].map(directoryId), before)
    assert.equal(resolved(original), 'Missing · ' + path + '\\数据集')
    assert.equal(describeLocation(original).unbound, false)
    assert.equal(describeLocation(unresolved).unbound, true)
    assert.equal(describeLocation('').unbound, false)
    assert.equal(describeLocation('@unbound/data').unbound, true)
  } finally {
    roots.value = old
    lang.value = 'zh-CN'
  }
})

test('localized queue state never confuses sampling with optimizer updates', () => {
  const run: Sample = {
    name: '训练',
    stage: 'train',
    status: 'running',
    activity: null,
    start_step: 0,
    plan: { total_steps: 100 },
    progress: { step: 4, it_per_sec: 1.5, eta_seconds: 90 },
  }
  for (const locale of ['en', 'zh-CN'] as const) {
    lang.value = locale
    const update = runningLine(run)
    assert.equal(update.percent, 4)
    assert.match(update.detail, locale === 'en' ? /1\.50 it\/s.*1m 30s/ : /1\.50 it\/s.*1分 30秒/)
    const sampling = runningLine({
      ...run,
      activity: { event: 'sample_progress', iteration: 6, iterations: 10 },
    })
    assert.equal(sampling.steps, update.steps)
    assert.equal(sampling.detail, '')
    assert.equal(sampling.phase, locale === 'en' ? 'Sampling · 6 / 10' : '采样 6 / 10')
    assert.equal(runningLine({ ...run, status: 'verifying' }).detail, '')
  }
})

test('every parameterized engine diagnostic matches its full template after indexing', () => {
  lang.value = 'en'
  try {
    for (const domain of ['service', 'validation']) {
      const path = new URL('../src/i18n/en/' + domain + '.json', import.meta.url)
      for (const source of Object.keys(JSON.parse(readFileSync(path, 'utf8')))) {
        if (!source.includes('{0}')) continue
        const args: string[] = []
        const input = source.replace(/\{(\d+)\}/g, (_, index) => (args[index] = 'value' + index))
        assert.equal(engineMessage(input), tx(source, ...args), source)
      }
    }
  } finally {
    lang.value = 'zh-CN'
  }
})

test('only known diagnostics change, interpolated file names and unknown diagnostics survive', () => {
  const path = 'H:\\模型\\训练\\{1}-$&.txt'
  const issue = '图片缺少同名 .txt 文本标签文件 ' + path
  lang.value = 'en'
  assert.equal(engineMessage(issue), 'Image needs a matching .txt caption file · ' + path)
  const small = 'data.bucket_step 分桶步长 64 大于原图短边 40，请减小步长或设为 0。图片 ' + path
  assert.equal(
    engineMessage(small),
    'The bucket step of 64 px exceeds the shorter side of 40 px. Reduce the step or use 0 for Auto. Image · ' +
      path,
  )
  notTranslated(
    engineMessage(
      'data.resolutions 与 data.megapixels 与 data.resolution 只能设置一个，请选择分辨率、MP 或多分辨率',
    ),
  )
  assert.equal(
    engineMessage('数据集 2 · ' + issue),
    'Dataset 2 · Image needs a matching .txt caption file · ' + path,
  )
  assert.equal(
    engineMessage('数据集 2 · data.stages 第 3 段 文本标签 JSON 解析失败 ' + path),
    'Dataset 2 · Dataset stage 3 · Could not parse caption JSON · ' + path,
  )
  assert.equal(engineMessage('未知新消息 ' + path), '未知新消息 ' + path)
  assert.equal(engineMessage('未知消息 · ' + path + '。'), '未知消息 · ' + path + '。')
  assert.equal(engineMessage('未知。'), '未知。')
  assert.equal(tx('{0}。', 'Off'), 'Off.')
  assert.equal(engineMessage('💾 模型 路径无效'), 'Invalid path for 💾 模型')
  assert.equal(
    engineMessage('training.max_epochs 与显式 max_steps 只能选择一个'),
    'Choose either training.max_epochs or explicit max_steps',
  )
  assert.equal(tx('{0} 项', 1), '1 item')
  assert.equal(tx('{0} 项', 2), '2 items')
  assert.equal(tx('constructor'), 'constructor')
  lang.value = 'zh-CN'
  assert.equal(engineMessage(issue), issue)
})

test('recovery tips and nested VRAM policy messages switch without losing readings', () => {
  const messages = [
    '数据集读取或配置异常',
    '核对目录、子目录开关、图像和同名文本标签，再从数据集节点预览。数据内容变化会影响完整续训。',
    '1 块冻结投影转入内存，64.0 MiB',
    '均衡 · 同类批次实测，初始 1.000 张/秒，缩减 0.990 张/秒（-1.00%），保留门槛为初始吞吐的 98%，保持缩减档',
    '动态激活缓存切换到「缩减」，预计下一批显存紧张，当前 2 个块使用梯度检查点，调整前设备可用 1.23 GiB',
    '梯度重算与激活缓存调度、冻结投影调度已开启（速度优先），通常每 5 步检查显存余量，首批和更大的微批在更新前预估。已免重算，速度优先仅在显存紧张时恢复检查点',
  ]
  lang.value = 'en'
  for (const source of messages) {
    const display = engineMessage(source)
    assert.doesNotMatch(display, /\p{Script=Han}/u)
    assert.deepEqual(display.match(/-?[\d.]*\d+%?/g), source.match(/-?[\d.]*\d+%?/g))
  }
  lang.value = 'zh-CN'
  for (const source of messages) assert.equal(engineMessage(source), source)
})
