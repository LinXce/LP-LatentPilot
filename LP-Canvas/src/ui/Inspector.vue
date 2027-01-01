<script setup lang="ts">
import LayerPicker from './LayerPicker.vue'
import LayerSummary from './LayerSummary.vue'
import SharedInputs from './SharedInputs.vue'
import ProjectionPicker from './ProjectionPicker.vue'
import { fallback, inheritedKeys, selectionValues } from '../flow/groupValues'
import { isSize, sizeKey } from '../flow/size'
import SizeMode from './SizeMode.vue'
import SizeNote from './SizeNote.vue'
import { grouped, groupScope, providers, providedKeys } from '../flow/valueLinks'
import { promote, promotable } from '../flow/promote'
import { showLibrary } from '../library/state'
import { resolved } from '../flow/resources'
import { LibraryBig } from '@lucide/vue'
import KernelRecipients from './KernelRecipients.vue'
import { Cable } from '@lucide/vue'
import Modal from './Modal.vue'
import ModuleInputs from './ModuleInputs.vue'
import PixelGlyph from './PixelGlyph.vue'
import { acceptsField, effective, parts } from '../flow/modules'
import PathPicker from './PathPicker.vue'
import { canPreview, preflight } from '../flow/preflight'
import { computed, nextTick, ref, watch } from 'vue'
import {
  Search,
  PanelRightClose,
  Trash2,
  Copy,
  RotateCcw,
  CircleHelp,
  ArrowUp,
  ArrowDown,
  ScanSearch,
} from '@lucide/vue'
import {
  current,
  doc,
  copy,
  paste,
  patch,
  remove,
  inspector,
  readonly,
  focusField,
  edit,
} from '../flow/editor'
import { catalogFor, enabled, fieldsFor, setField, commitField } from '../flow/fields'
import { computeConflicts } from '../flow/conditional'
import { modelProfile } from '../flow/layers'
import { specs, notify, online, snapshot } from '../client'
import { dataSearchTerm } from '../flow/dataNames'
import { label, display, quick } from '../flow/labels'
import { icons, color } from '../flow/visual'
import { selectedRun, recentFor } from '../run/observers'
import { observe } from '../run/state'
import { statuses } from '../run/protocol'
import { hints } from '../flow/hints'
import { users, isolate, targetFor, branchIndex } from '../flow/branches'
import { select, focus } from '../flow/editor'
import { shortKey } from '../flow/fields'
const needle = ref(''),
  help = ref('')
watch(
  () => current.value?.id,
  () => {
    needle.value = ''
    help.value = ''
  },
)
watch(
  focusField,
  async ({ key }) => {
    if (!key) return
    needle.value = ''
    await nextTick()
    const item = document.getElementById('in-' + key)
    item?.scrollIntoView({ block: 'center' })
    item?.focus({ preventScroll: true })
  },
  { immediate: true },
)
const unavailable = computed(() => {
  const n = current.value
  return n && ['runtime', 'precision'].includes(n.kind)
    ? computeConflicts(catalogFor(n), effective(doc.value, n))
    : new Map<string, string[]>()
})
const modeReasons = computed(() => [...new Set([...unavailable.value.values()].flat())].join('。'))
const warnings = computed(() =>
  current.value
    ? hints(doc.value, current.value, specs.value[current.value.kind], fieldsFor(current.value))
    : [],
)
const records = computed(() =>
  current.value?.kind === 'train' ? recentFor(doc.value.id, current.value.id) : [],
)
const affected = computed(() => (current.value ? users(doc.value, current.value.id) : []))
const tasks = computed(() => doc.value.nodes.filter((n) => n.kind === 'train'))
const titleFor = (id: string) =>
  tasks.value.find((n) => n.id === id)?.label || '训练 ' + (tasks.value.findIndex((n) => n.id === id) + 1)
const canIsolate = computed(() => affected.value.some((t) => t.id === doc.value.target))
function isolateHere() {
  try {
    const { nodes, edges, selected } = isolate(doc.value, current.value!.id)
    edit({ nodes, edges })
    select(selected)
    focus.value = { fit: true }
  } catch (e) {
    notify(e)
  }
}
const incoming = computed(() => {
  const host = current.value
  if (host?.kind !== 'dataset') return []
  const { byId, incoming } = branchIndex(doc.value)
  return (incoming.get(host.id) ?? [])
    .filter((e) => e.port === 'subset')
    .map((edge) => {
      const source = byId.get(edge.source)
      const ref = source?.params['data.directory']
      const path = typeof ref === 'string' ? resolved(ref) : ''
      const folder = path.startsWith('未绑定 · ')
        ? '目录未绑定'
        : path.split(/[/\\]/).filter(Boolean).at(-1)
      const name = source?.label?.trim() || folder || '未选择目录'
      return { edge, name, path }
    })
})
function reorder(i: number, delta: number) {
  const edges = [...doc.value.edges],
    a = edges.indexOf(incoming.value[i].edge),
    b = edges.indexOf(incoming.value[i + delta].edge)
  if (a < 0 || b < 0) return
  ;[edges[a], edges[b]] = [edges[b], edges[a]]
  edit({ edges })
}
const bound = computed(
  () =>
    new Set(
      current.value
        ? [
            ...providedKeys(providers(doc.value, current.value)),
            ...(grouped(doc.value, current.value) ? groupScope : []),
            ...parts(doc.value, current.value, specs.value).flatMap((p) => (p.source ? p.fields : [])),
          ]
        : [],
    ),
)
const moduleHost = computed(() => {
  const kind = current.value && specs.value[current.value.kind]?.module?.host
  if (current.value?.kind === 'layers') return '新建 LoRA 或分层训练策略'
  return kind && specs.value[kind]?.title
})
const connectedHosts = computed(() =>
  current.value && moduleHost.value
    ? (branchIndex(doc.value).outgoing.get(current.value.id)?.length ?? 0)
    : 0,
)
const fields = computed(() => {
  const n = current.value
  if (!n) return []
  if (n.version !== specs.value[n.kind]?.version) return []
  const values = effective(doc.value, n, specs.value)
  const search = dataSearchTerm(needle.value.toLowerCase().trim())
  const common = (quick[n.kind] ?? []).map((k) => (isSize(k) ? sizeKey(values) : shortKey(n, k)))
  return Object.entries(fieldsFor(n))
    .filter(
      ([k, f]) =>
        acceptsField(n.kind, k, f.owner, specs.value[n.kind]) &&
        (n.kind !== 'value' || Object.hasOwn(n.params, k)) &&
        !bound.value.has(k) &&
        (!isSize(k) || k === sizeKey(values)) &&
        !['output.directory', 'data.subsets'].includes(k),
    )
    .map(([k, f]) => ({
      key: k,
      f,
      modified: k in n.params,
      value: n.params[k] ?? (n.kind === 'layer_group' && inheritedKeys.includes(k) ? '' : f.default),
      placeholder:
        n.kind === 'layer_group' && inheritedKeys.includes(k)
          ? fallback(doc.value, n, k, snapshot.value)
          : undefined,
      allowed:
        (n.kind === 'value' || enabled(k, values, n.kind)) &&
        (k !== 'sample.use_ema' ||
          !affected.value.length ||
          affected.value.some((t) => Number(effective(doc.value, t)['training.ema_window'] ?? 0) > 0)),
      order: common.indexOf(k) < 0 ? 99 : common.indexOf(k),
    }))
    .filter(
      (o) =>
        (isSize(o.key) && '分辨率 mp 像素上限 data.resolution data.megapixels'.includes(search)) ||
        (o.key + label(o.key) + o.f.detail).toLowerCase().includes(search),
    )
    .sort((a, b) => a.order - b.order)
})
const layerSpec = computed(() => current.value && modelProfile(doc.value, current.value, snapshot.value))
const layerParams = computed(() =>
  current.value ? selectionValues(doc.value, current.value, snapshot.value) : {},
)
const microbatch = computed(() => {
  const n = current.value
  if (!n || !['train', 'batch'].includes(n.kind)) return
  const p = effective(doc.value, n)
  const size = Number(p['training.batch_size'] ?? 1),
    steps = Number(p['training.gradient_accumulation_steps'] ?? 1)
  return { size, steps, total: size * steps }
})
const askReset = ref(false)
const cleared = computed(() =>
  Object.keys(current.value?.params || {}).filter(
    (k) =>
      !bound.value.has(k) &&
      !k.startsWith('components.') &&
      k !== 'output.name' &&
      k !== 'model.search_dirs' &&
      !fieldsFor(current.value!)[k]?.path,
  ),
)
function reset() {
  const n = current.value!
  if (n.kind === 'value') {
    const key = Object.keys(n.params)[0]
    setField(n, key)
    askReset.value = false
    return
  }
  const keep = Object.entries(n.params).filter(([k]) => !cleared.value.includes(k))
  const hidden = Object.entries(n.inactive ?? {}).filter(([k]) => bound.value.has(k))
  patch(n.id, {
    params: Object.fromEntries(keep),
    inactive: hidden.length ? Object.fromEntries(hidden) : undefined,
  })
  askReset.value = false
}
function duplicateSelection() {
  copy()
  paste()
}
</script>
<template>
  <aside class="inspector pane">
    <div class="pane-title">
      <i class="pixel-tile"><PixelGlyph name="sliders" :size="16" /></i>
      <strong>节点参数</strong>
      <button title="收起参数" @click="inspector = false"><PanelRightClose :size="17" /></button>
    </div>
    <template v-if="current">
      <div class="identity">
        <i :style="{ '--tint': color(current.kind) }">
          <component :is="icons[current.kind] || icons.unknown" :size="20" />
        </i>
        <input
          aria-label="重命名节点"
          :disabled="readonly"
          :value="current.label || specs[current.kind]?.title || current.kind"
          @change="patch(current.id, { label: ($event.target as HTMLInputElement).value.trim() })"
        />
        <button title="复制节点" :disabled="readonly" @click="duplicateSelection">
          <Copy :size="15" />
        </button>
        <button title="删除选中节点" :disabled="readonly" @click="remove"><Trash2 :size="15" /></button>
      </div>
      <p class="tip" v-if="current.version !== specs[current.kind]?.version">
        该节点无法按当前版本解析，原始内容已保留。连接到此节点的任务无法执行。
      </p>
      <label class="filter">
        <Search :size="15" />
        <input v-model="needle" placeholder="搜索参数 / 原生字段" />
      </label>
      <div class="scroll" :key="current.id">
        <button
          v-if="
            !readonly &&
            current.version === specs[current.kind]?.version &&
            ['model', 'subset', 'dataset'].includes(current.kind)
          "
          class="outline shelf-action"
          aria-haspopup="dialog"
          @click="showLibrary(current.kind === 'model' ? 'model' : 'dataset', current.id)"
        >
          <LibraryBig :size="15" />
          {{
            current.kind === 'model'
              ? '从模型库选用'
              : current.kind === 'dataset'
                ? '从数据集库添加'
                : '从数据集库选用'
          }}
        </button>
        <SharedInputs :host="current" />
        <LayerSummary
          v-if="['adapter', 'new_lora', 'layers', 'layer_group'].includes(current.kind)"
          :flow="doc"
          :node="current"
        />
        <p v-if="microbatch" class="tip batch-upper">
          每次更新最多 {{ microbatch.size }} × {{ microbatch.steps }} =
          {{ microbatch.total }} 个样本。实际数量受分桶、动态批次和尾批影响。
        </p>
        <p class="tip" v-if="current.kind === 'validation'">
          按图片内容固定划分。也可以在「数据集」中启用「仅用于验证」，此处比例保持
          0。每次使用同一批图片和噪声。
        </p>
        <p class="tip" v-if="current.kind === 'grad_monitor'">
          间隔设为正数后，可在训练曲线的指标面板查看分层梯度与权重变化。仅 LoRA 支持输入通道统计。
        </p>
        <p class="tip" v-if="current.kind === 'comparison'">
          接收多个训练任务的指标，也可对比同一分支的历史记录。比较时读取提交快照，草稿修改不会改变历史。
        </p>
        <p class="tip" v-if="current.kind === 'layer_group'">
          未填的 Rank 和 Alpha 沿用「新建 LoRA」，学习率跟随各任务的优化器。同一层的同一投影只能分给一组。
        </p>
        <p class="tip" v-if="grouped(doc, current)">
          仅训练各分组选择的范围。断开所有分组后恢复本节点的训练范围。
        </p>
        <ModuleInputs :host="current" />
        <KernelRecipients v-if="current.kind === 'kernels' && specs.kernels" :node="current" />
        <p v-if="moduleHost" class="module-note">
          <template v-if="connectedHosts">
            已接入 {{ connectedHosts }} 个「{{ moduleHost }}」{{
              affected.length ? ' · ' + affected.length + ' 个训练目标' : ''
            }}
          </template>
          <template v-else>尚未连接。请将输出接入「{{ moduleHost }}」。</template>
        </p>
        <p v-if="moduleHost && specs[current.kind]?.module?.host === 'model'" class="tip">
          可指定本地分件，留空时沿用底模的搜索目录和补件设置。
        </p>
        <p v-for="(h, i) in warnings" :key="'warning' + i" class="warning hint">{{ h.message }}</p>
        <p v-if="current.kind === 'runtime' && !affected.length" class="warning hint">
          将「资源」输出连到训练任务的「运行资源」输入，设置才会生效。
        </p>
        <label v-if="records.length && !readonly" class="branch-info">
          画布观察记录
          <select
            :value="selectedRun(doc.id, current.id) ?? records[0]?.id"
            @change="observe(($event.target as HTMLSelectElement).value, true)"
          >
            <option v-for="r in records" :value="r.id" :key="r.id">
              {{ r.id.slice(0, 7) }} · {{ r.name }} · {{ statuses[r.status] }}
            </option>
          </select>
        </label>
        <div v-if="current.origin" class="branch-info">
          来源 {{ current.origin.run_id.slice(0, 8) }} · {{ current.origin.step }} 步
          {{ current.origin.ema ? ' · EMA' : '' }}
          <span :title="current.origin.sha256">SHA-256　{{ current.origin.sha256.slice(0, 16) }}…</span>
          <span>
            {{ current.kind === 'state' ? '恢复完整状态，保留总目标' : '权重初始化，从第 0 步开始' }}
          </span>
        </div>
        <div v-if="affected.length > 1" class="branch-info">
          <span>修改会影响 {{ affected.map((t) => titleFor(t.id)).join('、') }}</span>
          <button class="outline" :disabled="readonly || !canIsolate" @click="isolateHere">
            只给此分支复制
          </button>
        </div>
        <button
          v-else-if="affected.length && targetFor(doc, current) !== doc.target"
          :disabled="readonly"
          class="branch-info"
          @click="edit({ target: targetFor(doc, current) })"
        >
          切换到 {{ titleFor(affected[0].id) }} 分支
        </button>
        <div v-if="current.kind === 'dataset' && incoming.length > 1">
          <div class="section-name">数据集顺序</div>
          <div v-for="(row, j) in incoming" :key="row.edge.source" class="flex-row dataset-order">
            <span :title="row.path || row.name">{{ j + 1 }} · {{ row.name }}</span>
            <button
              title="上移数据集"
              :aria-label="'上移数据集 ' + row.name"
              :disabled="!j || readonly"
              @click="reorder(j, -1)"
            >
              <ArrowUp :size="14" />
            </button>
            <button
              title="下移数据集"
              :aria-label="'下移数据集 ' + row.name"
              :disabled="j === incoming.length - 1 || readonly"
              @click="reorder(j, 1)"
            >
              <ArrowDown :size="14" />
            </button>
          </div>
        </div>
        <div v-for="(o, i) in fields" :key="o.key">
          <div v-if="!i || (fields[i - 1].order !== 99 && o.order === 99)" class="section-name">
            {{ o.order === 99 ? '更多参数' : '常用设置' }}
          </div>
          <div
            :id="'field-' + o.key"
            :class="['field', { blocked: !o.allowed, boolean: o.f.type === 'bool' }]"
          >
            <div
              class="field-head"
              @contextmenu="
                (e) => {
                  if (o.allowed && promotable(current!, o.key, o.f)) {
                    e.preventDefault()
                    promote(current!, o.key, o.f)
                  }
                }
              "
            >
              <label :for="'in-' + o.key">{{ label(o.key) }}</label>
              <button
                :title="o.f.detail"
                :aria-label="label(o.key) + ' 参数详情'"
                @click="help = help === o.key ? '' : o.key"
              >
                <CircleHelp :size="14" />
              </button>
              <button
                v-if="promotable(current, o.key, o.f)"
                :disabled="readonly || !o.allowed"
                :aria-label="label(o.key) + ' 转为输入'"
                title="转为共享参数输入"
                @click="promote(current, o.key, o.f)"
              >
                <Cable :size="14" />
              </button>
              <button
                v-if="o.modified"
                class="modified"
                title="恢复默认"
                :disabled="readonly"
                @click="setField(current!, o.key)"
              >
                <RotateCcw :size="12" />
              </button>
            </div>
            <p v-if="help === o.key" class="detail">
              {{ o.f.detail }}
              <br />
              {{ o.key }} · 默认 {{ display(o.f.default) || '空' }}
            </p>
            <p
              v-if="o.key === 'runtime.compute_mode' && modeReasons"
              :class="unavailable.has(String(o.value)) ? 'error' : 'detail'"
            >
              {{ modeReasons }}
            </p>
            <p
              v-else-if="o.key === 'runtime.compute_mode' && o.value !== o.f.default && help !== o.key"
              class="detail"
            >
              <template v-if="o.value === 'fast_int8'">
                已量化的 INT8 底模可保留原始精度，浮点底模需将底模存储精度设为 INT8。
              </template>
              加速训练可能产生数值差异，完整续训需保留此模式。
            </p>
            <p
              v-if="o.key === 'runtime.kernel_mode' && o.value === 'experimental' && help !== o.key"
              class="detail"
            >
              额外融合可能改变浮点求和顺序和训练结果。完整续训请保留此策略，实际启用情况见训练日志。
            </p>
            <p v-if="o.key === 'sample.use_ema' && !o.allowed" class="detail">
              先在训练任务中启用 EMA 窗口。
            </p>
            <p v-if="!o.allowed && o.modified" class="error">与当前模式可能冲突，可点恢复默认移除此项。</p>
            <div class="control" :class="{ 'size-control': isSize(o.key) }">
              <SizeMode v-if="isSize(o.key)" :node="current" :disabled="!o.allowed" />
              <button
                v-if="o.f.type === 'bool'"
                :id="'in-' + o.key"
                class="toggle"
                :class="{ on: o.value }"
                role="switch"
                :aria-checked="Boolean(o.value)"
                :disabled="readonly || !o.allowed"
                @click="setField(current, o.key, !o.value)"
              ></button>
              <select
                v-else-if="o.f.choices.length"
                :id="'in-' + o.key"
                :value="o.value"
                :disabled="readonly || !o.allowed"
                @change="commitField(current!, o.key, $event)"
              >
                <option
                  v-for="v in o.f.choices"
                  :key="String(v)"
                  :value="v"
                  :disabled="o.key === 'runtime.compute_mode' && unavailable.has(String(v))"
                >
                  {{ display(v) }}
                </option>
              </select>
              <PathPicker
                v-else-if="o.f.path || o.key === 'model.search_dirs'"
                :field="o.key"
                :value="o.value"
                :disabled="readonly || !o.allowed"
                @change="setField(current!, o.key, $event)"
              />
              <LayerPicker
                v-else-if="o.key.endsWith('.blocks') && layerSpec"
                :layout="layerSpec"
                :params="layerParams"
                :ids="o.value as number[]"
                :field="o.key"
                :disabled="readonly || !o.allowed"
                @change="(v) => setField(current!, o.key, v)"
              />
              <ProjectionPicker
                v-else-if="o.key.endsWith('.projections') && layerSpec"
                :projections="layerSpec.targets.all"
                :values="o.value as string[]"
                :disabled="readonly || !o.allowed"
                @change="(v) => setField(current!, o.key, v)"
              />
              <textarea
                v-else-if="o.f.type === 'list'"
                :id="'in-' + o.key"
                rows="3"
                :value="(o.value as string[]).join('\n')"
                :disabled="readonly"
                placeholder="每行一项"
                @change="commitField(current!, o.key, $event)"
              ></textarea>
              <input
                v-else
                :id="'in-' + o.key"
                :value="o.value"
                :disabled="readonly || !o.allowed"
                :type="o.f.type === 'str' ? 'text' : 'number'"
                :placeholder="o.placeholder"
                :min="o.f.minimum ?? undefined"
                :max="o.f.maximum ?? undefined"
                step="any"
                @change="commitField(current!, o.key, $event)"
              />
            </div>
            <SizeNote v-if="isSize(o.key)" :node="current" :value="Number(o.value)" />
          </div>
        </div>
        <template v-if="['plan_preview', 'statistics'].includes(current.kind)">
          <p class="tip">
            {{
              current.kind === 'statistics'
                ? '连接「数据集处理」即可统计分辨率与重复文件。接入底模读取本地分词器，接入批次对照每轮分布。'
                : '接入训练任务的指标端口。预览会核对数据和模型，不下载文件，也不会将训练加入队列。'
            }}
          </p>
          <button
            class="primary"
            :disabled="!online || readonly || !!warnings.length"
            @click="preflight(current.kind, current.id)"
          >
            {{ current.kind === 'statistics' ? '统计数据集' : '预览训练计划' }}
          </button>
        </template>
        <template v-else-if="current.kind === 'preview'">
          <p class="tip">
            {{
              canPreview
                ? '查看分桶裁剪、水平翻转、蒙版处理和文本标签。仅在点击时读取已绑定的数据集。'
                : '请连接支持数据预览的引擎。'
            }}
          </p>
          <button
            class="primary"
            :disabled="!canPreview || readonly || !!warnings.length"
            @click="preflight('preview', current.id)"
          >
            预览处理结果
          </button>
        </template>
        <p v-else-if="!fields.length" class="tip">
          {{ needle ? '没有匹配的参数' : '此节点没有可编辑参数' }}
        </p>
      </div>
      <button
        v-if="['model', 'dataset'].includes(current.kind)"
        class="reset inspect-check"
        :disabled="!online || readonly"
        @click="preflight(current.kind, current.id)"
      >
        <ScanSearch :size="14" />
        {{ current.kind === 'model' ? '只检查模型' : '只检查数据集' }}
      </button>
      <button
        v-if="fields.length"
        :disabled="readonly || !cleared.length"
        class="reset"
        @click="askReset = true"
      >
        <RotateCcw :size="14" />
        恢复节点默认值
      </button>
      <Modal v-if="askReset" title="恢复节点默认值" @close="askReset = false">
        <p>仅重置当前组件的参数，保留资源绑定、输出名称和其他组件草稿。可撤销。</p>
        <p v-for="k in cleared" :key="k">
          {{ label(k) }}　{{ display(current.params[k]) }}　→　{{
            display(fieldsFor(current)[k]?.default) || '空'
          }}
        </p>
        <template #footer>
          <button @click="askReset = false">取消</button>
          <button class="primary" @click="reset">恢复默认</button>
        </template>
      </Modal>
    </template>
    <div v-else class="tip">
      选择节点以编辑参数。
      <br />
      双击空白处添加节点。
      <br />
      按住 Shift 拖动可框选多个节点。
      <br />
      当前工作流有 {{ doc.nodes.length }} 个节点。
    </div>
  </aside>
</template>
