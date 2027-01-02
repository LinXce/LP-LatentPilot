// Keep the handbook readable as plain text. Use its visible structure to update generated sections.
import { createHash } from 'node:crypto'
import { existsSync, readdirSync, readFileSync, renameSync, unlinkSync, writeFileSync } from 'node:fs'
import { fileURLToPath, pathToFileURL } from 'node:url'
import catalog from '../src/catalog.json' with { type: 'json' }
import { offline } from '../src/flow/graph.ts'
import { display, label, quick } from '../src/flow/labels.ts'
import { parameterCaption } from '../src/flow/parameterInfo.ts'
import { availableTemplates, templates } from '../src/flow/templates.ts'
import { tx, uiLocale, withMessages, type Locale } from '../src/i18n/core.ts'
import { english } from '../src/i18n/english.ts'
import { groups } from '../src/flow/visual.ts'
import type { Field, Scalar, Socket, Value } from '../src/flow/types.ts'

const file = (path: string) => fileURLToPath(new URL('../' + path, import.meta.url))
const read = (path: string) => readFileSync(file(path), 'utf8').replace(/\r\n/g, '\n')
export const handbook = 'docs/用户节点手册.md'
export const englishHandbook = 'docs/Node-Reference.en.md'
const en = () => uiLocale() === 'en-US'
const words = (zh: string, english: string) => (en() ? english : zh)
const listSeparator = () => words('、', ', ')
const checksum = 'tools/node-manual.sha256.txt'
const nodeSummary = /^`([\w-]+)` · /
const returnLink = () => words('[返回节点索引](#节点索引)', '[Back to node index](#node-index)')
const indexIntro = () => words('适用版本为 **LP-Canvas ', 'For **LP-Canvas ')
const indexNote = () =>
  words('同一字段在不同组合中只计一次。', 'Each field counts once across all combinations.')
const version: string = JSON.parse(read('package.json')).version
const { capabilities: caps, catalogs } = offline
const registry = catalog.capabilities.components
const nodes = caps.nodes
const combinations = Object.values(catalogs)
const fields: Record<string, Field> = Object.assign({}, ...combinations.map((c) => c.fields))
const entries = Object.entries(nodes)
const kinds = groups.flatMap((g) => g.kinds)
const modules = entries.filter(([, spec]) => spec.module)
const providers = new Map(
  modules.flatMap(([kind, spec]) => spec.module!.fields.map((key) => [key, kind] as const)),
)
const internal: Record<string, string> = {
  schema_version: '格式版本',
  architecture: '旧版架构',
  variant: '旧版变体',
  'lora.groups': '分层训练策略列表（仅 LoRA）',
  'training.stages': '训练阶段列表（按连接顺序执行）',
  'data.subsets': '数据集列表（有序）',
  'data.stages': '数据集排布（由阶段连线生成）',
  'output.directory': '本次运行目录',
}
const visible = (key: string) => !Object.hasOwn(internal, key)
const editable = Object.keys(fields).filter(visible)
const code = (value: unknown) => '`' + String(value) + '`'
// Use plain headings so previews that escape HTML can still navigate the manual.
const nodeHeading = (kind: string) =>
  tx(nodes[kind].title).replaceAll(' / ', words(' 与 ', ' and ')).replaceAll(' & ', ' and ')
const nodeLink = (kind: string, title = tx(nodes[kind].title)) =>
  '[' + title + '](#' + nodeHeading(kind).toLowerCase().replaceAll(' ', '-') + ')'
const section = (body: string[]) => body.filter(Boolean).join('\n\n')
function table(header: string[], rows: string[][]) {
  return [header, header.map(() => '---'), ...rows]
    .map(
      (row) =>
        '| ' + row.map((cell) => cell.replaceAll('|', '\\|').replace(/\r?\n/g, ' ')).join(' | ') + ' |',
    )
    .join('\n')
}

function index() {
  const modelGroups = new Set(templates.filter((t) => t.start).map((t) => t.group)).size
  const starters = new Set(templates.flatMap((t) => (t.start ? [t.start.purpose] : []))).size
  const examples = templates.filter((t) => !t.start).length
  return section([
    words(
      `${indexIntro()}${version}** 和 **LP-Trainer ${caps.engine_version}**。工作流格式 ${caps.workflow}，本机 API v${caps.api}。`,
      `${indexIntro()}${version}** and **LP-Trainer ${caps.engine_version}**. Workflow format ${caps.workflow}, local API v${caps.api}.`,
    ),
    words(
      `节点库共有 **${groups.length} 组、${entries.length} 类节点**，默认显示 ${modelGroups} 组底模，每组 ${starters} 个训练入口。另有 ${examples} 个专项示例。${modules.length} 个组件复用已有的 ${providers.size} 个字段。按原生字段名去重，全部组合合计 **${editable.length} 个可配置参数**，另有 ${Object.keys(internal).length} 个由服务、连线或兼容逻辑处理的字段。`,
      `**${entries.length} node types** in ${groups.length} groups. There are ${modelGroups} model families with ${starters} starter workflows each and ${examples} additional examples. The ${combinations.length} model and adapter combinations expose **${editable.length} configurable fields** plus ${Object.keys(internal).length} managed fields. The ${modules.length} components reuse ${providers.size} existing fields.`,
    ),
    table(
      en()
        ? ['Library group', 'Count', 'Connections and parameters']
        : ['节点库分组', '数量', '点击节点名查看接线和参数'],
      groups.map((g) => [tx(g.name), String(g.kinds.length), g.kinds.map((k) => nodeLink(k)).join(' · ')]),
    ),
    table(
      en()
        ? ['Base model', 'Adapter', 'Editable fields', 'All engine fields']
        : ['底模', '算法', '可在节点设置', '引擎字段总数'],
      combinations.map((c) => [
        display(c.base_model),
        display(c.adapter),
        String(Object.keys(c.fields).filter(visible).length),
        String(Object.keys(c.fields).length),
      ]),
    ),
    words(
      `${indexNote()}按条件暂时停用的参数仍计入所属组合。单张工作流最多容纳 ${caps.limits.nodes} 个节点和 ${caps.limits.edges} 条连线。`,
      `${indexNote()} Conditional settings are counted even when inactive. Each workflow can hold up to ${caps.limits.nodes} nodes and ${caps.limits.edges} links.`,
    ),
  ])
}

const typeNames = { str: '文本', int: '整数', float: '数值', list: '列表', bool: '开关' }
function option(v: Scalar) {
  const raw = code(v),
    title = display(v)
  return title === String(v) || title.toLowerCase() === String(v).toLowerCase() ? raw : title + ' ' + raw
}
function defaultText(v: Value) {
  if (v === '') return words('留空', 'Blank')
  if (typeof v === 'boolean') return display(v)
  if (Array.isArray(v)) return v.length ? code(JSON.stringify(v)) : words('空列表', 'Empty list')
  return code(v)
}
function defaults(key: string) {
  if (key === 'components.base_model') return code(registry.default)
  if (key === 'components.adapter')
    return code(registry.base_models.find((m) => m.id === registry.default)!.default_adapter)
  const available = combinations.filter((c) => Object.hasOwn(c.fields, key))
  const variants = new Set(available.map((c) => defaultText(c.fields[key].default)))
  if (variants.size === 1) return defaultText(fields[key].default)
  // Group defaults that vary by one selector. Never use the last catalog as a global default.
  for (const axis of ['base_model', 'adapter'] as const) {
    const groups = new Map(available.map((c) => [display(c[axis]), defaultText(c.fields[key].default)]))
    if (available.every((c) => groups.get(display(c[axis])) === defaultText(c.fields[key].default)))
      return [...groups].map(([name, v]) => name + words(' 用 ', ' → ') + v).join(words('，', ', '))
  }
  return available
    .map(
      (c) =>
        `${display(c.base_model)} / ${display(c.adapter)}${words(' 用 ', ' → ')}${defaultText(c.fields[key].default)}`,
    )
    .join(words('，', ', '))
}

function constraint(key: string, f: Field) {
  if (key === 'components.adapter' && fields['lora.dora'])
    return words(
      'LoRA（`lora`）、DoRA、LoKr（`lokr`）、LoHa（`loha`）、BOFT（`boft`）',
      'LoRA (`lora`), DoRA, LoKr (`lokr`), LoHa (`loha`), BOFT (`boft`)',
    )
  if (key === 'lora.dora') return words('选 DoRA 时开启', 'On when DoRA is selected')
  if (f.required && f.choices.length === 1)
    return words('必填，固定为 ', 'Required, fixed at ') + code(f.choices[0])
  if (f.choices.length) return f.choices.map(option).join(listSeparator())
  const types = en()
    ? { str: 'Text', int: 'Integer', float: 'Number', list: 'List', bool: 'Toggle' }
    : typeNames
  const parts: string[] = [f.path ? words('路径', 'Path') : types[f.type]]
  if (key.endsWith('.projections')) return words('投影名列表，不重复', 'Unique projection names')
  if (key.endsWith('.blocks'))
    return words('整数列表，按底模层号范围选择，不重复', 'Unique layer indices for this model')
  if (key === 'model.search_dirs') return words('目录列表', 'List of folders')
  if (key === 'output.name') return words('文件名，1–120 字符', 'File name, 1–120 characters')
  if (key === 'sample.prompts')
    return words(
      '有序列表，每项含 prompt、width 和 height，兼容旧版字符串',
      'Ordered list of prompt, width and height. Legacy strings are supported.',
    )
  if (key === 'boft.block_size')
    return words('整数，0 或 2–64 的偶数', 'Integer, 0 or an even value from 2 to 64')
  if (key === 'boft.constraint') return words('数值，0 或 0.000001–', 'Number, 0 or 0.000001–') + f.maximum
  if (key === 'lokr.factor') return words('整数，0 或 ≥ 2', 'Integer, 0 or ≥ 2')
  if (key === 'lokr.alpha') return words('数值，0 或 0.000001–', 'Number, 0 or 0.000001–') + f.maximum
  if (f.minimum !== null && f.maximum !== null) parts.push(`${f.minimum}–${f.maximum}`)
  else if (f.minimum !== null) parts.push('≥ ' + f.minimum)
  else if (f.maximum !== null) parts.push('≤ ' + f.maximum)
  if (f.multiple_of) parts.push(en() ? 'multiple of ' + f.multiple_of : f.multiple_of + ' 的倍数')
  return parts.join(words('，', ', '))
}

const modelLabel = (ids: string[]) => {
  const names = ids.map(display)
  const moss = ['moss_image_base', 'moss_image_sft']
  if (moss.every((id) => ids.includes(id))) {
    return ['MOSS', ...ids.filter((id) => !moss.includes(id)).map(display)].join(listSeparator())
  }
  return names.join(listSeparator())
}

// One row per native parameter, with each distinct constraint and description
// keyed to the models that actually supply it. Never pick the last profile.
function perModel(key: string, format: (f: Field) => string) {
  const byValue = new Map<string, Set<string>>()
  const available = combinations.filter((c) => c.fields[key])
  for (const c of available) {
    const text = format(c.fields[key])
    const ids = byValue.get(text) ?? new Set<string>()
    ids.add(c.base_model)
    byValue.set(text, ids)
  }
  if (byValue.size === 1) return [...byValue.keys()][0]
  return [...byValue].map(([s, ids]) => '**' + modelLabel([...ids]) + '**　' + s).join('　·　')
}
function applicability(key: string) {
  const models = registry.base_models.filter((m) =>
    combinations.some((c) => c.base_model === m.id && c.fields[key]),
  )
  return models.length === registry.base_models.length
    ? ''
    : words('仅适用于 ', 'Only for ') + modelLabel(models.map((m) => m.id)) + words('。', '. ')
}

const internalEn: Record<string, string> = {
  schema_version: 'Format version',
  architecture: 'Legacy architecture',
  variant: 'Legacy variant',
  'lora.groups': 'Layer groups (LoRA only)',
  'training.stages': 'Stages in connection order',
  'data.subsets': 'Ordered datasets',
  'data.stages': 'Dataset schedule built from stage connections',
  'output.directory': 'Run folder',
}
function parameterTable(keys: string[]) {
  return table(
    en()
      ? [
          visible(keys[0]) ? 'Control' : 'Managed setting',
          'Native field',
          'Engine default',
          'Type and choices',
          'Purpose',
        ]
      : [visible(keys[0]) ? '界面名称' : '字段含义', '原生字段', '引擎默认值', '类型与可选值', '作用'],
    keys.map((k) => {
      const name = (en() ? internalEn : internal)[k] ?? parameterCaption(k)
      return [
        name,
        code(k),
        defaults(k),
        perModel(k, (f) => constraint(k, f)),
        applicability(k) +
          perModel(k, (f) => tx(f.detail)) +
          (k === 'components.adapter' && fields['lora.dora']
            ? words(
                '。DoRA 保存为 `lora` 和 `lora.dora = true`。',
                ' DoRA uses `lora` with `lora.dora = true`.',
              )
            : ''),
      ]
    }),
  )
}

function connection(kind: string) {
  const { inputs, outputs } = nodes[kind]
  const incoming = (p: Socket) => {
    const sources = entries.filter(([, n]) => n.outputs.some((o) => p.types.includes(o.id)))
    if (en()) {
      const note = ['output', 'sample', 'checkpoint'].includes(p.id)
        ? ' (shareable across jobs)'
        : !p.many
          ? ''
          : p.id === 'value'
            ? ' (one source per field)'
            : ' (multiple, in order)'
      return tx(p.label) + ' ← ' + sources.map(([k]) => nodeLink(k)).join(' or ') + note
    }
    return (
      '「' +
      p.label +
      '」接 ' +
      sources.map(([k]) => nodeLink(k)).join(' 或 ') +
      (['output', 'sample', 'checkpoint'].includes(p.id)
        ? '（多个任务可共用）'
        : p.many
          ? p.id === 'value'
            ? '（每个字段一个来源）'
            : '（可接多个，顺序生效）'
          : '')
    )
  }
  const lines: string[] = []
  for (const required of [true, false]) {
    const pins = inputs.filter((p) => p.required === required && (!p.module || required))
    if (pins.length)
      lines.push(
        (required
          ? words('- **必接输入**　', '- **Required inputs**　')
          : words('- **可选输入**　', '- **Optional inputs**　')) +
          pins.map(incoming).join(words('，', ', ')),
      )
  }
  for (const out of outputs) {
    if (out.id === 'value') {
      lines.push(
        words(
          '- **输出「参数值」** → 含同名字段的「共享参数」输入',
          '- **Parameter value** → Shared parameter input with the same field name',
        ),
      )
      continue
    }
    const sinks = entries.flatMap(([k, n]) =>
      n.inputs
        .filter((p) => p.types.includes(out.id))
        .map((p) => nodeLink(k) + (en() ? ' · ' + tx(p.label) : ' 的「' + p.label + '」')),
    )
    lines.push(
      (en()
        ? '- **' + (out.id === 'output' ? 'Required output' : 'Output') + ' · ' + tx(out.label) + '** → '
        : (out.id === 'output' ? '- **必接输出「' : '- **输出「') + out.label + '」** → ') +
        sinks.join(listSeparator()),
    )
  }
  return lines.join('\n')
}

function nodeInfo(kind: string) {
  const spec = nodes[kind]
  const all =
    spec.fields ??
    spec.module?.fields ??
    editable.filter((k) => (kind === 'new_lora' ? k.startsWith('lora.') : fields[k].owner === kind))
  const delegated = new Set(spec.inputs.filter((p) => p.module).flatMap((p) => nodes[p.id].module!.fields))
  const direct = all.filter((k) => !delegated.has(k) && (!providers.has(k) || !!spec.module))
  const common = quick[kind] ?? []
  const rank = (key: string) => {
    const i = common.indexOf(key.replace(/^(lora|lokr|loha|boft)\./, ''))
    return i === -1 ? common.length : i
  }
  direct.sort((a, b) => rank(a) - rank(b))
  const groups = spec.inputs.filter((p) => p.module)
  function totalFor(keys: string[], method?: string) {
    const counts = combinations
      .filter((c) => !method || method === c.adapter)
      .map((c) => keys.filter((k) => c.fields[k]).length)
    const low = Math.min(...counts),
      high = Math.max(...counts)
    return low === high ? String(low) : low + '–' + high
  }
  const count = en()
    ? !all.length
      ? 'No separate training settings'
      : kind === 'adapter'
        ? [...new Set(combinations.map((c) => c.adapter))]
            .map((id) => display(id) + ' ' + totalFor(all, id))
            .join(', ') + ' fields including adapter choice'
        : 'Fields · ' +
          totalFor(
            all,
            ['layer_group', 'new_lora', 'lora_init', 'calibration', 'layers'].includes(kind)
              ? 'lora'
              : undefined,
          ) +
          (groups.length
            ? ' · ' +
              totalFor(
                all.filter((k) => !direct.includes(k)),
                kind === 'new_lora' ? 'lora' : undefined,
              ) +
              (kind === 'sample' ? ' from Sample prompts' : ' available as components')
            : spec.module
              ? ' · Shared with the parent node'
              : '')
    : !all.length
      ? '无独立训练参数'
      : kind === 'adapter'
        ? [...new Set(combinations.map((c) => c.adapter))]
            .map((id) => display(id) + ' ' + totalFor(all, id) + ' 项')
            .join(words('，', ', ')) + '（含算法选择）'
        : '共 ' +
          totalFor(
            all,
            ['layer_group', 'new_lora', 'lora_init', 'calibration', 'layers'].includes(kind)
              ? 'lora'
              : undefined,
          ) +
          ' 项参数' +
          (groups.length
            ? '，其中 ' +
              totalFor(
                all.filter((k) => !direct.includes(k)),
                kind === 'new_lora' ? 'lora' : undefined,
              ) +
              (kind === 'sample' ? ' 项由采样提示词提供' : ' 项可拆分')
            : spec.module
              ? '，与原节点共用'
              : '')
  const result = [code(kind) + ' · ' + count, connection(kind)]
  if (groups.length) {
    result.push(
      kind === 'sample'
        ? words(
            '**采样输入**　新建时自动连接下列组件。旧工作流支持内嵌提示词。',
            '**Sampling inputs**　New workflows connect these components automatically. Older workflows can keep embedded prompts.',
          )
        : words(
            '**可拆分的参数**　未接入组件时，以下参数在本节点编辑。点击组件名可查默认值和限制。',
            '**Optional components**　Edit these settings on this node until a component is connected. Follow each link for defaults and limits.',
          ),
    )
    result.push(
      table(
        en() ? ['Input port', 'Component', 'Settings'] : ['输入端口', '组件', '可设置的参数'],
        groups.map((p) => [
          tx(p.label),
          nodeLink(p.id),
          nodes[p.id].module!.fields.map(label).join(listSeparator()),
        ]),
      ),
    )
  }
  if (kind === 'adapter') {
    const shared = direct.filter((k) => combinations.every((c) => Object.hasOwn(c.fields, k)))
    result.push(parameterTable(shared))
    for (const name of new Set(combinations.map((c) => c.adapter))) {
      const params = direct.filter(
        (k) =>
          !shared.includes(k) && combinations.some((c) => c.adapter === name && Object.hasOwn(c.fields, k)),
      )
      if (params.length)
        result.push('**' + display(name) + words(' 参数**', ' settings**'), parameterTable(params))
    }
  } else if (kind === 'train_stage') {
    result.push(
      words(
        '从微调算法到训练任务依次串联，最多 32 段。各段学习率、曲线和预热默认沿用优化器，训练范围与算法实际创建的权重取交集。',
        'Chain up to 32 stages between Adapter and Training task. Each inherits the optimizer’s learning rate, schedule and warmup. A stage trains only weights that the adapter actually created.',
      ),
      parameterTable(['training.stage_optimizer']),
    )
  } else if (kind === 'layer_group') {
    result.push(
      en()
        ? `Choose the scope in ${nodeLink('layers')}. This group can override ${nodeLink('adapter', 'rank and alpha')} and ${nodeLink('optimizer', 'learning rate')}. Leave blank to inherit them.`
        : `训练范围见${nodeLink('layers')}。本组可覆盖${nodeLink('adapter', '秩和缩放')}及${nodeLink('optimizer', '学习率')}，留空时继承对应组件的值。`,
    )
  } else if (kind === 'new_lora') {
    result.push(
      en()
        ? `See ${nodeLink('adapter', 'LoRA adapter settings')} for rank, alpha, dropout, layer learning rates, LoRA+, DoRA and modulation.`
        : `秩、缩放、丢弃率、分层学习率、LoRA+、DoRA 和调制层与${nodeLink('adapter', '微调算法的 LoRA 参数')}相同。`,
    )
  } else if (direct.length) {
    if (groups.length) result.push(words('**保留在本节点的参数**', '**Settings kept on this node**'))
    result.push(parameterTable(direct))
  }
  result.push(returnLink())
  return section(result)
}

function restrictions() {
  const rules = new Map<string, { cells: string[]; variants: string[] }>()
  const show = (set: Record<string, Value>) =>
    Object.entries(set)
      .map(([key, v]) => code(key) + words(' 选 ', ' = ') + defaultText(v))
      .join(words('，', ', '))
  for (const c of combinations)
    for (const r of c.compatibility.requirements) {
      const id = JSON.stringify(r)
      const row = rules.get(id) ?? { cells: [show(r.when), show(r.requires), tx(r.detail)], variants: [] }
      row.variants.push(display(c.base_model) + ' / ' + display(c.adapter))
      rules.set(id, row)
    }
  return table(
    en() ? ['When', 'Also required', 'Reason'] : ['使用条件', '还需满足', '说明'],
    [...rules.values()].map(({ cells, variants }) =>
      variants.length === combinations.length
        ? cells
        : [variants.join(listSeparator()) + words(' 的 ', ' · ') + cells[0], ...cells.slice(1)],
    ),
  )
}

function validateCatalog() {
  if (
    new Set(kinds).size !== kinds.length ||
    kinds.length !== entries.length ||
    kinds.some((k) => !nodes[k])
  )
    throw Error('节点库分组与引擎目录不符')
  const claims = new Set<string>()
  for (const [kind, spec] of modules)
    for (const key of spec.module!.fields) {
      const host = spec.module!.host
      const parent = nodes[host]?.module
      if (claims.has(host + '|' + key)) throw Error('同一节点的多个组件接管相同字段 ' + key)
      claims.add(host + '|' + key)
      if (
        !visible(key) ||
        (parent
          ? !parent.fields.includes(key)
          : fields[key]?.owner !== (host === 'new_lora' ? 'adapter' : host)) ||
        !nodes[host]?.inputs.some((p) => p.module && p.id === kind)
      )
        throw Error('组件字段或端口不匹配 ' + key)
    }
  // A new per-model constraint or hidden field needs a human review.
  for (const k of Object.keys(internal)) if (!fields[k]) throw Error('请核对自动字段 ' + k)
  for (const k of editable) {
    if (!nodes[fields[k].owner] || label(k) === k) throw Error('缺少节点归属或中文名称 ' + k)
  }
  for (const k of Object.keys(fields)) {
    const set = combinations.filter((c) => c.fields[k])
    const first = set[0].fields[k]
    if (
      set.some(
        (c) =>
          c.fields[k].type !== first.type ||
          c.fields[k].owner !== first.owner ||
          c.fields[k].path !== first.path,
      )
    )
      throw Error('字段类型、路径或归属在不同组合中冲突 ' + k)
    for (const model of registry.base_models) {
      const descriptions = set.filter((c) => c.base_model === model.id)
      if (new Set(descriptions.map((c) => JSON.stringify({ ...c.fields[k], default: null }))).size > 1)
        throw Error('同一底模的参数限制还需区分算法 ' + k)
    }
  }
}

// Only the node summary through the return link belongs to the generator.
// Never search across another heading when an end line is missing.
export function manualSections(text: string) {
  const lines = text.replace(/\r\n/g, '\n').split('\n')
  const sections = new Map<string, { first: number; end: number; body: string }>()
  const expected = ['index', ...kinds, 'rules', 'internal']
  let group = ''
  let heading = -1
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]
    if (line.startsWith('## ')) group = line.slice(3)
    if (/^#{2,3} /.test(line)) heading = i
    let name = nodeSummary.exec(line)?.[1]
    if (line.startsWith(indexIntro())) name = 'index'
    if (line.startsWith(words('| 使用条件 |', '| When |'))) name = 'rules'
    if (line.startsWith(words('| 字段含义 |', '| Managed setting |'))) name = 'internal'
    if (!name) continue
    if (name !== expected[sections.size]) throw Error('手册章节缺失、重复或顺序错误，请核对 ' + name)
    const first = i
    if (name === 'rules' || name === 'internal') {
      if (group !== words('参数联动', 'Parameter dependencies')) throw Error('请核对参数联动表格位置')
      while (lines[i + 1]?.startsWith('|')) i++
    } else {
      const isIndex = name === 'index'
      if (isIndex) {
        if (lines[heading] !== words('## 节点索引', '## Node index')) throw Error('请核对节点索引标题')
      } else if (
        lines[heading] !== '### ' + nodeHeading(name) ||
        !groups.find((g) => tx(g.name) === group)?.kinds.includes(name) ||
        !lines
          .slice(heading + 1, i)
          .join('')
          .trim()
      )
        throw Error('请核对节点分组、标题和用途 ' + name)
      while (isIndex ? !lines[i].startsWith(indexNote()) : lines[i] !== returnLink()) {
        i++
        if (i >= lines.length || lines[i].startsWith('#') || nodeSummary.test(lines[i]))
          throw Error('手册章节未完整结束 ' + name)
      }
    }
    sections.set(name, { first, end: i + 1, body: lines.slice(first, i + 1).join('\n') })
  }
  if (sections.size !== expected.length) throw Error('手册缺少章节 ' + expected[sections.size])
  return { lines, sections }
}

export function renderManual(original: string, locale: Locale = 'zh-CN') {
  return withMessages(locale, english, () => renderLocalized(original))
}
function renderLocalized(original: string) {
  validateCatalog()
  const { lines, sections } = manualSections(original)
  const result: string[] = []
  let cursor = 0
  for (const [name, { first, end }] of sections) {
    result.push(...lines.slice(cursor, first))
    if (name === 'index') result.push(index())
    else if (name === 'rules') result.push(restrictions())
    else if (name === 'internal') result.push(parameterTable(Object.keys(internal)))
    else result.push(nodeInfo(name))
    cursor = end
  }
  const content = [...result, ...lines.slice(cursor)].join('\n')
  if (/^\[lp-(auto-|end-|catalog\])|<!-- lp[:\-]|<a id=/m.test(content))
    throw Error('请移除手册中遗留的生成标记和 HTML 锚点')
  for (const { title } of en() ? availableTemplates(caps.features, catalogs) : templates) {
    if (!content.includes('| ' + title + ' |')) throw Error('请在模板速查表补充 ' + title)
  }
  return content
}

function replaceFile(target: string, prev: string | undefined, next: string) {
  const temp = target + '.' + process.pid + '.tmp'
  writeFileSync(temp, next, { flag: 'wx' })
  try {
    if ((existsSync(target) ? readFileSync(target, 'utf8') : undefined) !== prev)
      throw Error('手册在生成过程中已变化，请重新同步')
    renameSync(temp, target)
  } catch (e) {
    unlinkSync(temp)
    throw e
  }
}

function main() {
  const prev = readFileSync(file(handbook), 'utf8')
  const next = renderManual(prev)
  const enPrev = readFileSync(file(englishHandbook), 'utf8')
  const enNext = renderManual(enPrev, 'en')
  const enChanged = enNext !== enPrev.replace(/\r\n/g, '\n')
  const translations = readdirSync(file('src/i18n/en'))
    .filter((name) => name.endsWith('.json'))
    .sort()
    .map((name) => read('src/i18n/en/' + name))
  const stamp =
    createHash('sha256')
      .update(
        [version, read('src/catalog.json'), read('src/flow/labels.ts'), next, enNext, ...translations].join(
          '\0',
        ),
      )
      .digest('hex') + '\n'
  const oldStamp = existsSync(file(checksum)) ? readFileSync(file(checksum), 'utf8') : undefined
  const changed = next !== prev.replace(/\r\n/g, '\n')
  const stale = stamp !== oldStamp?.replace(/\r\n/g, '\n')
  if ((changed || enChanged || stale) && process.argv.includes('--check'))
    throw Error('用户节点手册已过期，请运行 npm run docs:nodes')
  if (changed) replaceFile(file(handbook), prev, next)
  if (enChanged) replaceFile(file(englishHandbook), enPrev, enNext)
  if (stale) replaceFile(file(checksum), oldStamp, stamp)
  console.log(
    '中英文用户节点手册已同步，' + entries.length + ' 类节点，' + editable.length + ' 个可设置参数',
  )
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main()
