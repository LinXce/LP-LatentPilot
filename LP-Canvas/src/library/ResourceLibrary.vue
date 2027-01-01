<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref, watch, onScopeDispose, shallowRef } from 'vue'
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
  FolderPlus,
} from '@lucide/vue'
import Modal from '../ui/Modal.vue'
import MenuTabs from '../ui/MenuTabs.vue'
import { online, reconnect, connecting, snapshot } from '../client'
import { activePage, doc } from '../flow/editor'
import { readWorkflow } from '../flow/graph'
import type { Params } from '../flow/types'
import { available as canInspect, inspectWeights } from '../weights/state'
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
import ModelTools from './models/ModelTools.vue'
import ResourcePreview from './ResourcePreview.vue'
import ResourceEmpty from './ResourceEmpty.vue'
import AgentReference from './AgentReference.vue'
import './styles.css'
import './collections.css'
import './models/access.css'
import { useModelActivity, type ModelTool, type ScannedModel } from './models/access'

defineEmits<{ sample: [row: Item, group: number] }>()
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
    !!snapshot.value.capabilities.model_manager,
)
const tool = shallowRef<ModelTool>()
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

const {
  host,
  target,
  targets,
  directoryOnly,
  shared,
  append,
  paired,
  choice,
  choiceIndex,
  multiData,
  empty,
  trainsHoldout,
  different,
  action,
  effect,
} = useTargets(kind, row, pairsOnly)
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

function quantize(progress = false) {
  tool.value = { id: 'quantize', progress }
}
const graph = computed(() => {
  if (row.value?.kind !== 'workflow') return
  try {
    return readWorkflow(JSON.stringify(row.value.payload))
  } catch {
    return
  }
})
const title = computed(() => titles[kind.value])
const shownAccess = computed(
  () => list.value.find((item) => item.id === row.value?.id)?.accessed ?? row.value?.accessed,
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
  if (tool.value?.id === 'download') follow()
  if (tool.value?.id === 'quantize') followPacking()
  tool.value = undefined
  await reload(key)
  notice.value = message
}
function editModel(item: ScannedModel) {
  form.value = { kind: 'model', name: item.name, payload: { ...item.params } }
}
function downloadModel(item?: ScannedModel) {
  tool.value = { id: 'download', initial: item }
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

    <ModelTools
      v-if="tool"
      :tool="tool"
      :busy="toolBusy"
      :row="row"
      :index="choiceIndex"
      @close="close"
      @done="imported"
      @edit="editModel"
      @download="downloadModel"
      @busy="toolBusy = $event"
      @follow="follow"
      @follow-packing="followPacking"
    />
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
          :title="tx('检查已有的微调权重')"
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
          <button @click="tool = { id: 'repair' }">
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
      <button @click="tool = { id: 'comfy' }" :aria-label="tx('导入 ComfyUI 模型')">
        <FolderInput />
        <span>
          <strong>{{ tx('导入 ComfyUI 模型') }}</strong>
          <small>{{ tx('识别整合包和外部路径配置') }}</small>
        </span>
      </button>
      <button @click="tool = { id: 'scan' }" :aria-label="tx('扫描本地模型')">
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

            <ResourcePreview
              v-if="choice"
              v-model="choiceIndex"
              :row="row"
              :choice="choice"
              :graph="graph"
              :show-versions="canVersion && versionsFor === row.id"
              :paired="paired"
              :effect="effect"
              :trains-holdout="trainsHoldout"
            />
          </template>
          <ResourceEmpty
            v-else-if="!error"
            :kind="kind"
            :model-page="modelPage"
            :has-target="!!host"
            :filtered="!!query"
            :pairs-only="pairsOnly"
            @create="create(false, pairsOnly)"
            @clear="query = ''"
          />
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
