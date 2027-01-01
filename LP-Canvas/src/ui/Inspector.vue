<script setup lang="ts">
import KeyHint from './KeyHint.vue'
import BundleInspector from './BundleInspector.vue'
import { selectedBundle } from '../flow/presetActions'
import PixelGlyph from './PixelGlyph.vue'
import { classic, folds, rememberDetails } from '../theme'
import ParameterFields from './ParameterFields.vue'
import FavoriteFields from './FavoriteFields.vue'
import { Star } from '@lucide/vue'
import { captionHint } from '../flow/captions'
import {
  boundKeys,
  parameterRows,
  matchingRows,
  optionalParameter,
  changedParameter,
} from '../flow/parameterRows'
import LayerSummary from './LayerSummary.vue'
import SharedInputs from './SharedInputs.vue'
import TrainingStages from './TrainingStages.vue'
import { grouped } from '../flow/valueLinks'
import { roleKey } from '../flow/validationMode'
import { hasInterval } from '../flow/intervals'
import { showLibrary, supportsPairs } from '../library/state'
import { isTextSlider } from '../flow/slider'
import DatasetPreviewButton from '../library/DatasetPreviewButton.vue'
import AccelerationPanel from './AccelerationPanel.vue'
import { resolved } from '../flow/resources'
import { LibraryBig, FileSearch } from '@lucide/vue'
import { available as canInspect, inspectWeights } from '../weights/state'
import { inspectionSource } from '../weights/branch'
import KernelRecipients from './KernelRecipients.vue'
import Modal from './Modal.vue'
import ModuleInputs from './ModuleInputs.vue'
import { SlidersHorizontal } from '@lucide/vue'
import { effective } from '../flow/modules'
import { canPreview, preflight } from '../flow/preflight'
import { computed, nextTick, ref, watch } from 'vue'
import {
  Search,
  PanelRightClose,
  Maximize2,
  Trash2,
  Copy,
  RotateCcw,
  ArrowUp,
  ChevronDown,
  ArrowDown,
  ScanSearch,
} from '@lucide/vue'
import { current, doc, copy, paste, patch, remove, inspector, readonly, edit } from '../flow/editor'
import { fieldsFor, focusField, setField } from '../flow/fields'
import { resetOverride } from '../flow/graph'
import { specs, notify, online } from '../client'
import { label, display } from '../flow/labels'
import { icons, color } from '../flow/visual'
import { selectedRun, recentFor } from '../run/observers'
import { observe } from '../run/monitor'
import { statuses } from '../run/protocol'
import { hints } from '../flow/hints'
import { users, isolate, targetFor, branchIndex } from '../flow/branches'
import { select, focus } from '../flow/editor'
import { trackDraftInput } from '../flow/draftInput'
defineEmits<{ expand: [] }>()
const needle = ref('')
const showFavorites = ref(false)
const keyForDetails = computed(() => JSON.stringify([doc.value.id, current.value?.id]))
// Jumping to a field may temporarily reveal it without changing the user's preference.
const reveal = ref(false)
const advanced = computed(() => reveal.value || !folds.value.split('\n').includes(keyForDetails.value))
function toggleDetails() {
  rememberDetails(keyForDetails.value, !advanced.value)
  reveal.value = false
}
const fieldHelp = ref('')
watch(keyForDetails, () => {
  showFavorites.value = false
  needle.value = ''
  reveal.value = false
  fieldHelp.value = ''
})
watch(
  focus,
  async ({ id, field: key }) => {
    if (!id || !key || id !== current.value?.id) return
    showFavorites.value = false
    needle.value = ''
    await nextTick()
    if (!advanced.value && extra.value.some((row) => row.key === key)) {
      reveal.value = true
      await nextTick()
    }
    if (id !== current.value?.id) return
    const item = document.getElementById('in-' + key)
    item?.scrollIntoView({ block: 'center' })
    focusField(item, id, key)
  },
  { immediate: true },
)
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
    .filter((e) => e.port === 'subset' && byId.get(e.source)?.kind === 'subset')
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
const bound = computed(() => (current.value ? boundKeys(current.value) : new Set<string>()))
const moduleHost = computed(() => {
  const hosts = current.value && specs.value[current.value.kind]?.module?.hosts
  if (hosts) return hosts.map((s) => specs.value[s].title).join('或')
  const kind = current.value && specs.value[current.value.kind]?.module?.host
  if (current.value?.kind === 'layers') return '新建 LoRA 或分层训练策略'
  return kind && specs.value[kind]?.title
})
const connectedHosts = computed(() =>
  current.value && moduleHost.value
    ? (branchIndex(doc.value).outgoing.get(current.value.id)?.length ?? 0)
    : 0,
)
const editable = computed(() => (current.value ? parameterRows(current.value, bound.value) : []))
const fields = computed(() => matchingRows(editable.value, needle.value))
const common = computed(() =>
  needle.value.trim() ? fields.value : fields.value.filter((row) => !optionalParameter(row)),
)
const extra = computed(() => (needle.value.trim() ? [] : fields.value.filter(optionalParameter)))
const modifiedCount = computed(() => extra.value.filter(changedParameter).length)
const captionNote = computed(() => {
  const n = current.value
  if (!n || !['subset', 'caption'].includes(n.kind) || needle.value.trim()) return ''
  const values = effective(doc.value, n, specs.value)
  return captionHint(
    String(values['data.caption_format'] ?? 'text'),
    String(values['data.caption_extension'] ?? '.txt'),
  )
})
const microbatch = computed(() => {
  const n = current.value
  if (!n || !['train', 'batch'].includes(n.kind)) return
  const p = effective(doc.value, n)
  const size = Number(p['training.batch_size'] ?? 1),
    steps = Number(p['training.gradient_accumulation_steps'] ?? 1)
  return { size, steps, total: size * steps }
})
const askReset = ref(false)
const cleared = computed(() => {
  const n = current.value
  if (!n) return []
  const fields = fieldsFor(n)
  // Legacy imports can use an implicit engine default that differs from a new node.
  const keys = new Set(Object.keys(n.params))
  for (const row of editable.value) if (row.modified) keys.add(row.key)
  return [...keys].filter(
    (k) =>
      !bound.value.has(k) &&
      !k.startsWith('components.') &&
      !(k === roleKey && n.params[k] === true) &&
      k !== 'output.name' &&
      (n.params[k] ?? fields[k]?.default) !== resetOverride(k) &&
      k !== 'model.search_dirs' &&
      !fields[k]?.path,
  )
})
function reset() {
  const n = current.value!
  if (n.kind === 'value') {
    const key = Object.keys(n.params)[0]
    setField(n, key)
    askReset.value = false
    return
  }
  const params = { ...n.params }
  for (const key of cleared.value) {
    const preset = resetOverride(key)
    if (preset === undefined) delete params[key]
    else params[key] = preset
  }
  const hidden = Object.entries(n.inactive ?? {}).filter(([k]) => bound.value.has(k))
  const drafts = { ...n.drafts }
  if (hasInterval(n)) delete drafts.interval
  if (n.kind === 'runtime') delete drafts.acceleration_mode
  patch(n.id, {
    ...(n.kind === 'runtime' && specs.value.runtime?.strategies ? { acceleration: 'auto' as const } : {}),
    params,
    drafts: Object.keys(drafts).length ? drafts : undefined,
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
  <aside class="inspector pane" aria-label="节点参数">
    <div class="pane-title">
      <i v-if="classic" class="pixel-tile"><PixelGlyph name="sliders" /></i>
      <SlidersHorizontal v-else class="pane-icon" :size="17" aria-hidden="true" />
      <strong>节点参数</strong>
      <button
        class="favorite-open"
        title="常用参数"
        aria-label="常用参数"
        :aria-pressed="showFavorites"
        @click="showFavorites = !showFavorites"
      >
        <Star :size="16" :fill="showFavorites ? 'currentColor' : 'none'" />
      </button>
      <button
        class="expand-parameters"
        title="展开训练面板，集中编辑参数"
        aria-label="展开训练面板"
        @click="$emit('expand')"
      >
        <Maximize2 :size="14" />
        训练面板
      </button>
      <button title="收起参数" @click="inspector = false"><PanelRightClose :size="17" /></button>
    </div>
    <FavoriteFields v-if="showFavorites" prefix="fav-side-" />
    <BundleInspector v-else-if="selectedBundle" />
    <template v-else-if="current">
      <div class="identity">
        <i :style="{ '--tint': color(current.kind) }">
          <component :is="icons[current.kind] || icons.unknown" :size="20" />
        </i>
        <input
          aria-label="重命名节点"
          @input="trackDraftInput"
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
            (['model', 'subset', 'dataset'].includes(current.kind) ||
              (supportsPairs && current.kind === 'slider' && !isTextSlider(current.params)))
          "
          class="outline shelf-action"
          aria-haspopup="dialog"
          @click="showLibrary(current.kind === 'model' ? 'model' : 'dataset', current.id)"
        >
          <LibraryBig :size="15" />
          {{
            current.kind === 'model'
              ? '从模型库选用'
              : current.kind === 'slider'
                ? '从数据集库选择配对图片'
                : current.kind === 'dataset'
                  ? '从数据集库添加'
                  : '从数据集库选用'
          }}
        </button>
        <DatasetPreviewButton
          v-if="current.kind === 'subset' && current.version === specs[current.kind]?.version"
          :params="effective(doc, current, specs)"
        />
        <AccelerationPanel v-if="current.kind === 'runtime'" :node="current" />
        <button
          v-if="current.kind === 'weights' && canInspect"
          class="outline"
          @click="inspectWeights(inspectionSource(doc, current))"
        >
          <FileSearch :size="15" />
          检查权重
        </button>
        <TrainingStages v-if="current.kind === 'train'" :task="current" />
        <p v-if="current.kind === 'train_stage'" class="tip">
          串联在微调算法与训练任务之间。仅更新所选范围内的权重，学习率、曲线、预热留空时随优化器，填 0
          步停用本段预热。首段初始化优化器，后续段可继承上一段仍在训练的参数状态。
        </p>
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
        <KernelRecipients
          v-if="
            specs[current.kind]?.module?.host === 'kernels' ||
            ['kernels', 'muon_kernel', 'transfer'].includes(current.kind)
          "
          :node="current"
        />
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
          将「加速」输出连到训练任务的「训练加速」输入，设置才会生效。
        </p>
        <div v-if="records.length && !readonly" class="branch-info">
          画布观察记录
          <select
            aria-label="画布观察记录"
            :value="selectedRun(doc.id, current.id) ?? records[0]?.id"
            @change="observe(($event.target as HTMLSelectElement).value, true)"
          >
            <option v-for="r in records" :value="r.id" :key="r.id">
              {{ r.id.slice(0, 7) }} · {{ r.name }} · {{ statuses[r.status] }}
            </option>
          </select>
        </div>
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
        <ParameterFields v-model:help="fieldHelp" :current="current" :fields="common" sections />
        <p v-if="captionNote" class="tip">{{ captionNote }}</p>
        <button
          v-if="extra.length"
          class="optional-parameters outline"
          :aria-label="advanced ? '收起更多参数' : '展开更多参数'"
          :aria-expanded="advanced"
          @click="toggleDetails"
        >
          <ChevronDown :size="15" />
          {{ advanced ? '收起' : '展开' }}详细设置 · {{ extra.length }} 项
          <small v-if="modifiedCount">已修改 {{ modifiedCount }} 项</small>
        </button>
        <ParameterFields
          v-if="advanced && extra.length"
          v-model:help="fieldHelp"
          :current="current"
          :fields="extra"
          sections
        />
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
        <p v-if="current.params[roleKey]">此目录仍仅用于验证。需要改回训练时，请在「数据集用途」中切换。</p>
        <p v-for="k in cleared" :key="k">
          {{ label(k) }}　{{ display(current.params[k] ?? fieldsFor(current)[k]?.default) }}　→　{{
            display(resetOverride(k) ?? fieldsFor(current)[k]?.default) || '空'
          }}
        </p>
        <template #footer>
          <button @click="askReset = false">取消</button>
          <button class="primary" @click="reset">恢复默认</button>
        </template>
      </Modal>
    </template>
    <div v-else class="inspector-empty">
      <div class="tip">
        选择节点以编辑参数。
        <br />
        双击空白处添加节点。
        <br />
        按住
        <KeyHint keys="Shift" />
        拖动可框选多个节点。
        <br />
        当前工作流有 {{ doc.nodes.length }} 个节点。
      </div>
      <img src="/inspector-idle.png" alt="" draggable="false" decoding="async" />
    </div>
  </aside>
</template>
