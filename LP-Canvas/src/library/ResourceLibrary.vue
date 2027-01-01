<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref, watch, onScopeDispose, defineAsyncComponent } from 'vue'
import {
  Box,
  Database,
  Workflow,
  Plus,
  RefreshCw,
  Save,
  FolderInput,
  FileOutput,
  Copy,
  Pencil,
  Trash2,
  FileUp,
  FileSearch,
  ImagePlus,
  ArrowUpRight,
  History,
  Download,
  Shrink,
  FolderSearch,
  FolderSync,
  ArrowLeft,
  FolderPlus,
} from '@lucide/vue'
import Modal from '../ui/Modal.vue'
import MenuTabs from '../ui/MenuTabs.vue'
import { online, reconnect, connecting, specs, snapshot } from '../client'
import { activePage, doc } from '../flow/editor'
import { display } from '../flow/labels'
import { modelKey, readWorkflow } from '../flow/graph'
import type { Params } from '../flow/types'
import { available as canInspect, inspectWeights } from '../weights/state'
import { emptySlot } from './subsets'
import { effective } from '../flow/modules'
import { selectedItem } from './collections'
import CollectionPicker from './CollectionPicker.vue'
import {
  available,
  supportsSets,
  supportsPairs,
  pageBusy,
  opened,
  type Kind,
  type Item,
  titles,
  dateLabel,
  useRecords,
  canOrder,
  canVersion,
  canPreviewDataset,
} from './state'
import ShelfIndex from './ShelfIndex.vue'
import { useTargets } from './targets'
import { useActions } from './actions'
import EntryForm from './EntryForm.vue'
import WorkflowPreview from './WorkflowPreview.vue'
import PresetPreview from './PresetPreview.vue'
import Inventory from './Inventory.vue'
import AgentReference from './AgentReference.vue'
import './styles.css'
import './collections.css'
import './models/access.css'
import { useModelActivity, type ModelTool, type ScannedModel } from './models/access'

defineEmits<{ sample: [row: Item, group: number] }>()
const DatasetGallery = defineAsyncComponent(() => import('./DatasetGallery.vue'))
const PairGallery = defineAsyncComponent(() => import('./PairGallery.vue'))
const WorkflowVersions = defineAsyncComponent(() => import('./WorkflowVersions.vue'))
const ModelScan = defineAsyncComponent(() => import('./models/ModelScan.vue'))
const ModelRepair = defineAsyncComponent(() => import('./models/ModelRepair.vue'))
const ModelDownload = defineAsyncComponent(() => import('./models/ModelDownload.vue'))
const ModelQuantize = defineAsyncComponent(() => import('./models/ModelQuantize.vue'))
const versionsFor = ref(opened.value?.versions)
const tabs = [
  {
    id: 'model',
    get label() {
      return tx('模型')
    },
    icon: Box,
  },
  {
    id: 'dataset',
    get label() {
      return tx('数据集')
    },
    icon: Database,
  },
  {
    id: 'workflow',
    get label() {
      return tx('工作流')
    },
    icon: Workflow,
  },
] as const
const kind = ref<Kind>(opened.value?.kind ?? 'model')
const inline = !!opened.value?.page
const modelPage = computed(
  () =>
    inline &&
    available.value &&
    kind.value === 'model' &&
    supportsSets.value &&
    snapshot.value.capabilities.model_manager,
)
const tool = ref<ModelTool>()
const downloadPreset = ref<ScannedModel>()
const toolBusy = ref(false)
watch(modelPage, (value) => {
  if (!value) tool.value = undefined
})
const fromSlider =
  supportsPairs.value && doc.value.nodes.some((n) => n.kind === 'slider' && n.id === opened.value?.host)
const pairsOnly = computed(() => fromSlider && kind.value === 'dataset')
const {
  query,
  order,
  sortBy,
  offset,
  total,
  limit,
  list,
  selected: row,
  active,
  error,
  loading,
  load,
  select,
  reload,
} = useRecords(kind, true, fromSlider, versionsFor.value)
watch(row, (item) => {
  if (item && item.id !== versionsFor.value) versionsFor.value = undefined
})
const paired = computed(
  () => pairsOnly.value || (kind.value === 'dataset' && !!row.value?.collection?.paired),
)
const { host, target, targets, directoryOnly, shared, append } = useTargets(kind, paired)
const { form, removing, pending, create, revise, importFile, exported, workflow, apply, removeItem } =
  useActions(kind, host, error)
if (inline) {
  watch(
    [pending, toolBusy],
    ([value, locked]) => {
      pageBusy.value = !!value || locked
    },
    { flush: 'sync' },
  )
  onScopeDispose(() => {
    pageBusy.value = false
  })
}
const file = ref<HTMLInputElement>(),
  side = ref<HTMLElement>()
const notice = ref('')
const canQuantize = computed(
  () => !!modelPage.value && snapshot.value.capabilities.features.includes('model_quantization'),
)
const modelsVisible = () =>
  !!modelPage.value && !tool.value && !form.value && !removing.value && !pending.value
async function completed(item: { name: string; id: string }) {
  await load(offset.value, active.value || item.id, true)
  notice.value = tx('模型已就绪 · {0}', item.name)
}
const { label: transferLabel, follow } = useModelActivity(modelsVisible, completed)
const { label: packingLabel, follow: followPacking } = useModelActivity(
  () => canQuantize.value && modelsVisible(),
  completed,
  'quantize',
)
const showPackingProgress = ref(false)
function quantize(progress = false) {
  showPackingProgress.value = progress
  tool.value = 'quantize'
}
const choiceIndex = ref(0)
watch(
  row,
  (item) => {
    choiceIndex.value = item?.collection?.primary ?? 0
  },
  { flush: 'sync' },
)
const choice = computed(() => row.value && selectedItem(row.value, choiceIndex.value))
const gallery = computed(() => canPreviewDataset.value && choice.value?.kind === 'dataset')
const multiData = computed(
  () => row.value?.kind === 'dataset' && (row.value.collection?.entries.length ?? 0) > 1,
)
const slot = computed(() => emptySlot(doc.value, host.value))
const empty = computed(() => multiData.value && slot.value)
const trainsHoldout = computed(
  () =>
    choice.value?.kind === 'dataset' &&
    (choice.value.payload as Params)['data.validation_only'] === true &&
    host.value?.kind === 'subset' &&
    (directoryOnly.value || !slot.value) &&
    !effective(doc.value, host.value)['data.validation_only'],
)
const graph = computed(() => {
  if (row.value?.kind !== 'workflow') return
  try {
    return readWorkflow(JSON.stringify(row.value.payload))
  } catch {
    return
  }
})
const unknown = computed(() => graph.value?.nodes.some((n) => specs.value[n.kind]?.version !== n.version))
const different = computed(() => {
  if (row.value?.kind !== 'model' || !host.value) return
  const next = (row.value.payload as Params)[modelKey]
  return next !== (host.value.params[modelKey] ?? 'moss_image_base') ? display(next) : ''
})
const title = computed(() => titles[kind.value])
const shownAccess = computed(
  () => list.value.find((item) => item.id === row.value?.id)?.accessed ?? row.value?.accessed,
)
const action = computed(() =>
  paired.value
    ? host.value
      ? tx('填入正负目录')
      : tx('新建 Slider LoRA')
    : !host.value
      ? tx('添加到画布')
      : append.value
        ? tx('添加数据集')
        : kind.value === 'model'
          ? tx('填入模型路径')
          : directoryOnly.value
            ? tx('填入数据目录')
            : tx('应用目录与标签'),
)
const canCapture = computed(
  () =>
    host.value &&
    (!append.value || supportsSets.value) &&
    !workflow.value &&
    (!paired.value || supportsPairs.value),
)
function close() {
  if (toolBusy.value || pending.value) return
  if (tool.value) tool.value = undefined
  else opened.value = undefined
}
async function imported(message: string, key = '') {
  if (tool.value === 'download') follow()
  if (tool.value === 'quantize') followPacking()
  tool.value = undefined
  await reload(key)
  notice.value = message
}
function editModel(item: ScannedModel) {
  form.value = { kind: 'model', name: item.name, payload: { ...item.params } }
}
function downloadModel(item?: ScannedModel) {
  downloadPreset.value = item
  tool.value = 'download'
}
async function saved(key: string) {
  tool.value = undefined
  form.value = undefined
  await reload(key)
  if (row.value?.id === key) notice.value = tx('已保存到本机资源库')
}
watch([kind, query, active], () => {
  notice.value = ''
})
watch(
  row,
  () => {
    if (side.value) side.value.scrollTop = 0
  },
  { flush: 'post' },
)
async function agentChanged(key: string, revision: number) {
  await load(offset.value, key, true)
  if (row.value?.id === key && row.value.revision >= revision)
    notice.value = tx('已刷新到第 {0} 版，当前画布保持原样', row.value.revision)
}
async function remove() {
  if (await removeItem()) {
    await load(offset.value)
    notice.value = tx('条目已移除')
  }
}
</script>
<template>
  <Modal
    :inline="inline"
    :title="inline ? tx('{0}管理', title) : tx('资源库')"
    class="resource-window"
    :class="{ 'with-gallery': kind === 'dataset' && canPreviewDataset }"
    @close="close"
  >
    <template #heading>
      <span class="shelf-tag">{{ tx('本机') }}</span>
    </template>
    <div v-if="tool" class="model-tool-title">
      <button class="outline" :disabled="toolBusy" @click="tool = undefined">
        <ArrowLeft :size="16" />
        {{ tx('返回模型库') }}
      </button>
      <h2>
        {{
          {
            comfy: tx('导入 ComfyUI 模型'),
            scan: tx('扫描本地模型'),
            repair: tx('修复模型路径'),
            download: tx('下载模型'),
            quantize: tx('创建量化副本'),
          }[tool]
        }}
      </h2>
    </div>
    <div v-else class="shelf-head" :class="{ 'model-head': modelPage }" :inert="pending">
      <span v-if="inline" class="shelf-caption">
        {{ tx('本机{0}', title) }}
        <b>{{ total }}</b>
      </span>
      <MenuTabs v-else id="shelf" v-model="kind" :label="tx('资源类型')" :items="tabs" />
      <div class="actions" v-if="available">
        <button
          v-if="kind === 'model' && canInspect"
          @click="inspectWeights({ model: choice?.payload as Params | undefined, title: choice?.name })"
          :title="tx('检查已有的 LoRA 或 LoKr 权重')"
        >
          <FileSearch />
          {{ tx('检查权重') }}
        </button>
        <template v-if="workflow">
          <input ref="file" hidden type="file" accept=".json" @change="importFile" />
          <button @click="file?.click()">
            <FileUp />
            {{ tx('导入文件') }}
          </button>
        </template>
        <button
          v-else-if="canCapture"
          @click="create(true)"
          :title="
            append
              ? tx('读取已连接到「数据集处理」的所有数据集')
              : tx('读取下方选中的{0}节点', kind === 'model' ? tx('底模') : tx('数据集'))
          "
        >
          <Save />
          {{ append ? tx('保存所连数据集') : tx('从节点保存') }}
        </button>
        <button v-if="kind === 'dataset' && supportsPairs" @click="create(false, true)">
          <ImagePlus />
          {{ tx('新建配对图片') }}
        </button>
        <template v-if="modelPage">
          <button v-if="canQuantize && packingLabel" class="outline" @click="quantize(true)">
            <Shrink />
            {{ packingLabel }}
          </button>
          <button @click="tool = 'repair'">
            <FolderSync />
            {{ tx('修复路径') }}
          </button>
          <button class="outline" :aria-label="tx('下载模型')" @click="downloadModel()">
            <Download />
            {{ tx('下载模型') }}
            <span class="model-transfer" v-if="transferLabel">{{ transferLabel }}</span>
          </button>
        </template>
        <button v-else-if="!pairsOnly" class="primary" @click="create()">
          <Plus />
          {{
            workflow ? (activePage.binding ? tx('另存为副本') : tx('保存当前工作流')) : tx('新建{0}', title)
          }}
        </button>
      </div>
    </div>
    <nav class="model-entry" :aria-label="tx('接入本地模型')" v-if="modelPage && !tool" :inert="pending">
      <button @click="tool = 'comfy'" :aria-label="tx('导入 ComfyUI 模型')">
        <FolderInput />
        <span>
          <strong>{{ tx('导入 ComfyUI 模型') }}</strong>
          <small>{{ tx('识别整合包和外部路径配置') }}</small>
        </span>
      </button>
      <button @click="tool = 'scan'" :aria-label="tx('扫描本地模型')">
        <FolderSearch />
        <span>
          <strong>{{ tx('扫描本地模型') }}</strong>
          <small>{{ tx('多目录匹配底模与分件') }}</small>
        </span>
      </button>
      <button @click="create()" :aria-label="tx('手动添加模型')">
        <FolderPlus />
        <span>
          <strong>{{ tx('手动添加模型') }}</strong>
          <small>{{ tx('指定权重、分词器和搜索目录') }}</small>
        </span>
      </button>
    </nav>
    <ModelScan
      v-if="tool === 'comfy' || tool === 'scan'"
      :comfy="tool === 'comfy'"
      @busy="toolBusy = $event"
      @done="imported"
      @edit="editModel"
      @download="downloadModel"
    />
    <ModelRepair v-else-if="tool === 'repair'" @busy="toolBusy = $event" @done="imported" />
    <ModelQuantize
      v-else-if="tool === 'quantize'"
      :item="row"
      :index="choiceIndex"
      :show-progress="showPackingProgress"
      @busy="toolBusy = $event"
      @follow="followPacking"
      @done="imported"
    />
    <ModelDownload
      v-else-if="tool === 'download'"
      :initial="downloadPreset"
      @follow="follow"
      @busy="toolBusy = $event"
      @done="imported"
    />
    <p v-if="available && !workflow && !supportsSets" class="shelf-warn shelf-compat" role="status">
      {{
        tx(
          '当前服务仅支持单组。请在任务结束后从「设置 → 资源与服务」退出旧服务，重新打开启动器即可使用多路径。',
        )
      }}
    </p>
    <section
      v-if="!tool"
      id="shelf-panel"
      class="shelf-body"
      :role="inline ? 'region' : 'tabpanel'"
      :aria-label="inline ? tx('{0}资源', title) : undefined"
      :aria-labelledby="inline ? undefined : 'shelf-' + kind"
      :inert="pending"
    >
      <div class="shelf-offline" v-if="!available">
        <strong>{{ online ? tx('当前引擎未提供资源库') : tx('请先连接本机引擎') }}</strong>
        <p>
          {{
            tx(
              '模型、数据集和命名工作流保存在 LP-Trainer 的本机服务目录。离线时可以导入或导出工作流文件，也可以打开最近草稿。',
            )
          }}
        </p>
        <button class="outline" :disabled="connecting" @click="reconnect">
          <RefreshCw />
          {{ tx('重新连接') }}
        </button>
      </div>
      <template v-else>
        <ShelfIndex
          v-model="query"
          :kind="kind"
          :order="order"
          :items="list"
          :active="active"
          :offset="offset"
          :total="total"
          :limit="limit"
          :loading="loading"
          @sort="sortBy"
          @select="select($event, true)"
          @page="load"
          @refresh="load(offset, active, true)"
        />
        <div ref="side" class="shelf-detail" :aria-busy="loading">
          <p v-if="error" class="error" role="alert">{{ error }}</p>
          <p v-else-if="notice" role="status">{{ notice }}</p>
          <p v-if="loading" role="status">{{ tx('正在读取{0}…', title) }}</p>
          <template v-else-if="row">
            <AgentReference
              :row="row"
              :index="choiceIndex"
              :busy="pending || !!form || !!removing"
              @changed="agentChanged"
            />
            <div class="shelf-meta">
              <span>
                {{ tx('更新于') }}
                <time>{{ dateLabel.format(row.updated) }}</time>
                <span v-if="canOrder" class="shelf-access">
                  {{ shownAccess ? tx('访问于 {0}', dateLabel.format(shownAccess)) : tx('尚未访问') }}
                </span>
              </span>
              <div class="actions">
                <button
                  v-if="workflow && canVersion"
                  :disabled="!graph"
                  :aria-pressed="versionsFor === row.id"
                  @click="versionsFor = versionsFor === row.id ? undefined : row.id"
                >
                  <History />
                  {{ versionsFor === row.id ? tx('返回预览') : tx('版本管理') }}
                </button>
                <button
                  v-if="canQuantize"
                  class="outline"
                  :disabled="pending || !choice || !!choice.issues.length"
                  :title="tx('压缩所选路径组的底模主干，保留原文件')"
                  @click="quantize()"
                >
                  <Shrink />
                  {{ tx('量化副本') }}
                </button>
                <button @click="revise(row, 'edit', choiceIndex)">
                  <Pencil />
                  {{ workflow ? tx('重命名') : tx('编辑') }}
                </button>
                <button @click="revise(row, 'copy', choiceIndex)" :disabled="workflow && !graph">
                  <Copy />
                  {{ tx('复制') }}
                </button>
                <button
                  v-if="workflow"
                  @click="exported(row)"
                  :title="tx('导出跨设备副本，用同名资源替代本机路径，移除单图调整')"
                  :disabled="!graph"
                >
                  <FileOutput />
                  {{ tx('导出') }}
                </button>
                <button class="danger" @click="removing = row">
                  <Trash2 />
                  {{ tx('移除') }}
                </button>
              </div>
            </div>
            <template v-if="row.kind === 'workflow'">
              <WorkflowVersions
                v-if="canVersion && graph && versionsFor === row.id"
                :key="row.id + ':' + row.revision"
                :row="row"
                :graph="graph"
              />
              <WorkflowPreview v-else-if="graph" :graph="graph" />
              <p class="error" v-else>{{ tx('当前画布无法读取此工作流，原件已保留。') }}</p>
              <p v-if="unknown" class="shelf-warn">
                {{ tx('包含当前引擎不支持的节点，打开后请检查连线和节点版本。') }}
              </p>
            </template>
            <template v-else-if="paired && row.collection">
              <p v-if="row.issues.length" class="error">{{ tx('目录失效，请编辑并重新选择两端图片。') }}</p>
              <PairGallery v-else :key="row.id + ':' + row.revision" :group="row.collection" />
            </template>
            <template v-else-if="choice">
              <template v-if="gallery && row.collection && !multiData">
                <p v-if="row.collection.note" class="resource-note">{{ row.collection.note }}</p>
                <p
                  v-if="
                    row.collection.entries[0]?.name &&
                    row.collection.entries[0].name !== tx('数据集 1') &&
                    row.collection.entries[0].name !== row.name
                  "
                  class="shelf-effect"
                >
                  {{ row.collection.entries[0].name }}
                </p>
              </template>
              <CollectionPicker v-else-if="row.collection" v-model="choiceIndex" :row="row" />
              <p v-if="empty" class="shelf-effect">
                {{
                  tx(
                    '「接入整组」会先填入空白的「数据集」节点，再把其余数据集按顺序接到「数据集处理」，可一次撤销。',
                  )
                }}
              </p>
              <p v-else-if="host && !choice.issues.length" class="shelf-effect">
                <template v-if="row.kind === 'model'">
                  {{ tx('将替换目标的全部模型路径。未指定的分件恢复自动查找，离线和下载设置保持不变。') }}
                </template>
                <template v-else-if="append">
                  {{ tx('将新建「数据集」节点，并追加到「数据集处理」的输入末尾，保留现有顺序。') }}
                </template>
                <template v-else-if="directoryOnly">
                  {{
                    tx(
                      '只更换图片目录，保留子目录、文本标签和训练设置。切换目录会清除旧图片的裁切、排除和独立蒙版。',
                    )
                  }}
                </template>
                <template v-else>
                  {{ tx('更新目录、独立蒙版、图片调整和文本标签，保留节点的训练和验证设置。') }}
                </template>
              </p>
              <component
                :is="gallery ? DatasetGallery : 'div'"
                v-bind="
                  gallery ? { params: choice.issues.length ? undefined : (choice.payload as Params) } : {}
                "
              >
                <PresetPreview :row="choice" :key="choiceIndex" :trains-holdout="trainsHoldout" />
                <Inventory
                  v-if="!choice.issues.length || (row.collection?.entries.length ?? 0) > 1"
                  :kind="row.kind"
                  :payload="choice.payload as Params"
                  :row="row"
                  :index="choiceIndex"
                  @select="choiceIndex = $event"
                />
              </component>
            </template>
          </template>
          <section class="model-guide" v-else-if="modelPage && !query && !error">
            <h2>{{ tx('接入第一套底模') }}</h2>
            <p>{{ tx('已有 ComfyUI 时，选择整合包最外层即可。导入只保存路径，不会复制权重。') }}</p>
            <dl>
              <dt>{{ tx('主模型 DiT') }}</dt>
              <dd>{{ tx('选择 MOSS-Image Base / SFT、Anima 或 Krea 2 的权重。') }}</dd>
              <dt>{{ tx('文本编码器') }}</dt>
              <dd>{{ tx('把文本标签转换为模型能理解的特征。') }}</dd>
              <dt>VAE</dt>
              <dd>{{ tx('负责图像和潜空间之间的转换。') }}</dd>
              <dt>{{ tx('分词器') }}</dt>
              <dd>{{ tx('通常随 ComfyUI 或底模一起安装，选择根目录更容易找到。') }}</dd>
            </dl>
            <p>
              {{
                tx(
                  '分件不齐时，可在扫描结果里只下载缺少的部分。添加后，{0}。',
                  host
                    ? tx('在下方选择目标节点并点「填入模型路径」')
                    : tx('点击「添加到画布」创建底模节点'),
                )
              }}
            </p>
          </section>
          <div class="shelf-empty" v-else-if="!error">
            <component :is="tabs.find((t) => t.id === kind)?.icon" />
            <h2>
              {{
                query
                  ? tx('没有匹配的资源')
                  : workflow
                    ? tx('保存常用工作流')
                    : kind === 'model'
                      ? tx('为模型绑定本机路径')
                      : tx('管理图片与文本标签')
              }}
            </h2>
            <p v-if="!query">
              {{
                workflow
                  ? tx('保存当前画布，之后可从「打开工作流」继续编辑。')
                  : kind === 'model'
                    ? supportsSets
                      ? tx('为底模添加完整管线或分件路径。同一底模可保存多套路径。')
                      : tx('选择底模类型和本地管线，或单独指定分件。')
                    : pairsOnly
                      ? tx('选择正负方向的图片目录，按相对子目录与文件名配对。')
                      : supportsSets
                        ? tx('添加图片目录和文本标签，再在工作流中设置训练和验证选项。')
                        : tx('保存图片目录和文本标签等设置。')
              }}
            </p>
            <button
              v-if="!query && !modelPage"
              class="outline empty-action"
              @click="create(false, pairsOnly)"
            >
              <Plus :size="16" />
              {{ workflow ? tx('保存此画布') : pairsOnly ? tx('创建图片对') : tx('创建{0}条目', title) }}
            </button>
            <button v-if="query" class="outline" @click="query = ''">{{ tx('清除搜索') }}</button>
          </div>
        </div>
      </template>
    </section>
    <template v-if="available && !tool" #footer>
      <template v-if="!workflow">
        <div class="shelf-target">
          <div class="target-choice">
            {{ tx('目标节点') }}
            <select :aria-label="tx('目标节点')" v-model="target" :disabled="pending">
              <option v-for="t in targets" :key="t.id" :value="t.id">{{ t.name }}</option>
              <option value="">
                {{
                  tx(
                    '新建{0}节点',
                    paired ? 'Slider LoRA' : kind === 'model' ? tx('底模组件') : tx('数据集'),
                  )
                }}
              </option>
            </select>
          </div>
          <span v-if="shared > 1" class="shelf-warn">{{ tx('影响 {0} 个训练目标', shared) }}</span>
          <label v-if="host?.kind === 'subset'">
            <input type="checkbox" v-model="directoryOnly" :disabled="pending" />
            {{ tx('只替换目录') }}
          </label>
          <span v-if="different" class="shelf-warn">
            {{ tx('会切换到 {0} 并恢复相应的底模草稿', different) }}
          </span>
        </div>
        <button
          v-if="inline && kind === 'model' && snapshot.capabilities.features.includes('local_sampling')"
          class="outline"
          :disabled="pending || !choice || !!choice.issues.length"
          :title="tx('在生图采样中使用当前底模和路径组')"
          @click="row && $emit('sample', row, choiceIndex)"
        >
          <ImagePlus :size="15" />
          {{ tx('用此模型采样') }}
        </button>
        <button
          v-if="multiData && row && !paired"
          class="outline batch-action"
          :disabled="pending || !!row.issues.length"
          :title="
            row.issues.length
              ? tx('请先修复失效的数据集')
              : empty
                ? tx('填入空白节点并连接其余数据集')
                : append
                  ? tx('追加到「数据集处理」的输入末尾，可一次撤销')
                  : tx('新建「数据集处理」并连接全部数据集，保留现有节点')
          "
          @click="apply(row, false, choiceIndex, true)"
        >
          <Plus :size="16" />
          {{ empty ? tx('接入整组') : append ? tx('添加全部数据集') : tx('新建整组数据集') }}
        </button>
        <button
          class="primary"
          :disabled="
            pending ||
            !choice ||
            !!choice.issues.length ||
            (paired && (!!row?.issues.length || !supportsPairs))
          "
          @click="row && apply(row, directoryOnly, choiceIndex)"
        >
          <ArrowUpRight />
          {{ action }}
        </button>
      </template>
      <template v-else>
        <span class="shelf-current" :title="doc.name">{{ tx('当前画布　{0}', doc.name) }}</span>
        <div class="grow" />
        <button
          v-if="versionsFor !== row?.id"
          :disabled="pending || !graph"
          class="outline"
          @click="row && revise(row, 'update')"
        >
          {{ tx('用当前画布更新') }}
        </button>
        <button class="primary" :disabled="pending || !graph" @click="row && apply(row, false)">
          <FolderInput />
          {{ tx('打开工作流') }}
        </button>
      </template>
    </template>
    <EntryForm v-if="form" :initial="form" @close="form = undefined" @saved="saved($event.id)" />
    <Modal
      v-if="removing"
      :title="tx('移除库中条目')"
      class="shelf-confirm"
      @close="!pending && (removing = undefined)"
    >
      <p v-if="removing.kind === 'workflow' && removing.info.file">
        {{
          tx(
            '确认移除「{0}」及其工作流文件？文件将备份到 backups/workflows，当前画布和历史任务会保留。',
            removing.name,
          )
        }}
        <strong v-if="canVersion">{{ tx('手动保存的工作流版本也会移除。') }}</strong>
      </p>
      <p v-else>
        {{ tx('确认从资源库移除「{0}」？本机模型文件、图片、当前画布和历史任务均会保留。', removing.name) }}
      </p>
      <template #footer>
        <button :disabled="pending" @click="removing = undefined">{{ tx('取消') }}</button>
        <button class="danger" :disabled="pending" @click="remove">{{ tx('确认移除') }}</button>
      </template>
    </Modal>
  </Modal>
</template>
