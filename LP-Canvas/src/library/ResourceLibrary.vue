<script setup lang="ts">
import { computed, ref, watch, onScopeDispose } from 'vue'
import {
  Box,
  Database,
  Workflow,
  Plus,
  RefreshCw,
  Save,
  FolderInput,
  Download,
  Copy,
  Pencil,
  Trash2,
  FileUp,
  ArrowUpRight,
} from '@lucide/vue'
import Modal from '../ui/Modal.vue'
import MenuTabs from '../ui/MenuTabs.vue'
import { online, reconnect, connecting, specs } from '../client'
import { doc } from '../flow/editor'
import { display } from '../flow/labels'
import { modelKey, readWorkflow } from '../flow/graph'
import type { Params } from '../flow/types'
import { emptySlot } from './subsets'
import { selectedItem } from './collections'
import CollectionPicker from './CollectionPicker.vue'
import {
  available,
  supportsSets,
  pageBusy,
  opened,
  type Kind,
  titles,
  dateLabel,
  useRecords,
  canOrder,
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

const tabs = [
  { id: 'model', label: '模型', icon: Box },
  { id: 'dataset', label: '数据集', icon: Database },
  { id: 'workflow', label: '工作流', icon: Workflow },
] as const
const kind = ref<Kind>(opened.value?.kind ?? 'model')
const inline = !!opened.value?.page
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
} = useRecords(kind)
const { host, target, targets, directoryOnly, shared, append } = useTargets(kind)
const { form, removing, pending, create, revise, importFile, exported, workflow, apply, removeItem } =
  useActions(kind, host, error)
if (inline) {
  watch(
    pending,
    (value) => {
      pageBusy.value = !!value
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
const choiceIndex = ref(0)
watch(
  row,
  (item) => {
    choiceIndex.value = item?.collection?.primary ?? 0
  },
  { flush: 'sync' },
)
const choice = computed(() => row.value && selectedItem(row.value, choiceIndex.value))
const multiData = computed(
  () => row.value?.kind === 'dataset' && (row.value.collection?.entries.length ?? 0) > 1,
)
const empty = computed(() => multiData.value && emptySlot(doc.value, host.value))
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
  !host.value
    ? '添加到画布'
    : append.value
      ? '添加数据集'
      : kind.value === 'model'
        ? '填入模型路径'
        : directoryOnly.value
          ? '填入数据目录'
          : '应用数据集设置',
)
const canCapture = computed(() => host.value && (!append.value || supportsSets.value) && !workflow.value)
function close() {
  if (!pending.value) opened.value = undefined
}
async function saved(key: string) {
  form.value = undefined
  await reload(key)
  if (row.value?.id === key) notice.value = '已保存到本机资源库'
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
    notice.value = '已刷新到第 ' + row.value.revision + ' 版，当前画布保持原样'
}
async function remove() {
  if (await removeItem()) {
    await load(offset.value)
    notice.value = '条目已移除'
  }
}
</script>
<template>
  <Modal
    :inline="inline"
    :title="inline ? title + '管理' : '资源库'"
    class="resource-window"
    @close="close"
  >
    <template #heading><span class="shelf-tag">本机</span></template>
    <div class="shelf-head" :inert="pending">
      <span v-if="inline" class="shelf-caption">
        本机{{ title }}
        <b>{{ total }}</b>
      </span>
      <MenuTabs v-else id="shelf" v-model="kind" label="资源类型" :items="tabs" />
      <div class="actions" v-if="available">
        <template v-if="workflow">
          <input ref="file" hidden type="file" accept=".json" @change="importFile" />
          <button @click="file?.click()">
            <FileUp />
            导入文件
          </button>
        </template>
        <button
          v-else-if="canCapture"
          @click="create(true)"
          :title="
            append
              ? '读取已连接到「数据集处理」的所有数据集'
              : '读取下方选中的' + (kind === 'model' ? '底模' : '数据集') + '节点'
          "
        >
          <Save />
          {{ append ? '保存所连数据集' : '从节点保存' }}
        </button>
        <button class="primary" @click="create()">
          <Plus />
          {{ workflow ? '保存当前工作流' : '新建' + title }}
        </button>
      </div>
    </div>
    <p v-if="available && !workflow && !supportsSets" class="shelf-warn shelf-compat" role="status">
      当前服务仅支持单组。请在任务结束后从「设置 → 资源与服务」退出旧服务，重新打开启动器即可使用多路径。
    </p>
    <section
      id="shelf-panel"
      class="shelf-body"
      :role="inline ? 'region' : 'tabpanel'"
      :aria-label="inline ? title + '资源' : undefined"
      :aria-labelledby="inline ? undefined : 'shelf-' + kind"
      :inert="pending"
    >
      <div class="shelf-offline" v-if="!available">
        <strong>{{ online ? '当前引擎未提供资源库' : '请先连接本机引擎' }}</strong>
        <p>
          模型、数据集和命名工作流保存在 LP-Trainer
          的本机服务目录。离线时可在工作流菜单中打开文件、另存或查看最近工作流。
        </p>
        <button class="outline" :disabled="connecting" @click="reconnect">
          <RefreshCw />
          重新连接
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
          <p v-if="loading" role="status">正在读取{{ title }}…</p>
          <template v-else-if="row">
            <AgentReference
              :row="row"
              :index="choiceIndex"
              :busy="pending || !!form || !!removing"
              @changed="agentChanged"
            />
            <div class="shelf-meta">
              <span>
                更新于
                <time>{{ dateLabel.format(row.updated) }}</time>
                <span v-if="canOrder" class="shelf-access">
                  {{ shownAccess ? '访问于 ' + dateLabel.format(shownAccess) : '尚未访问' }}
                </span>
              </span>
              <div class="actions">
                <button @click="revise(row, 'edit', choiceIndex)">
                  <Pencil />
                  {{ workflow ? '重命名' : '编辑' }}
                </button>
                <button @click="revise(row, 'copy', choiceIndex)" :disabled="workflow && !graph">
                  <Copy />
                  复制
                </button>
                <button v-if="workflow" @click="exported(row)" :disabled="!graph">
                  <Download />
                  导出
                </button>
                <button class="danger" @click="removing = row">
                  <Trash2 />
                  移除
                </button>
              </div>
            </div>
            <template v-if="row.kind === 'workflow'">
              <WorkflowPreview v-if="graph" :graph="graph" />
              <p class="error" v-else>当前画布无法读取此工作流，原件已保留。</p>
              <p v-if="unknown" class="shelf-warn">
                包含当前引擎不支持的节点，打开后请检查连线和节点版本。
              </p>
            </template>
            <template v-else-if="choice">
              <CollectionPicker v-if="row.collection" v-model="choiceIndex" :row="row" />
              <p v-if="empty" class="shelf-effect">
                「接入整组」会先填入空白的「数据集」节点，再把其余数据集按顺序接到「数据集处理」，可一次撤销。
              </p>
              <p v-else-if="host && !choice.issues.length" class="shelf-effect">
                <template v-if="row.kind === 'model'">
                  将替换目标的全部模型路径。未指定的分件恢复自动查找，离线和下载设置保持不变。
                </template>
                <template v-else-if="append">
                  将新建「数据集」节点，并追加到「数据集处理」的输入末尾，保留现有顺序。
                </template>
                <template v-else-if="directoryOnly">
                  只更换图片目录，保留目标的文本标签、重复次数和增强等设置。
                </template>
                <template v-else>
                  将替换「数据集」节点的全部设置。「数据集处理」中的分辨率和分桶保持不变。
                </template>
              </p>
              <PresetPreview :row="choice" :key="choiceIndex" />
              <Inventory
                v-if="!choice.issues.length || (row.collection?.entries.length ?? 0) > 1"
                :kind="row.kind"
                :payload="choice.payload as Params"
                :row="row"
                :index="choiceIndex"
                @select="choiceIndex = $event"
              />
            </template>
          </template>
          <div class="shelf-empty" v-else-if="!error">
            <component :is="tabs.find((t) => t.id === kind)?.icon" />
            <h2>
              {{
                query
                  ? '换个关键词试试'
                  : workflow
                    ? '保存常用工作流'
                    : kind === 'model'
                      ? '为模型绑定本机路径'
                      : '管理训练集与验证集'
              }}
            </h2>
            <p v-if="!query">
              {{
                workflow
                  ? '保存后可从本机服务重新打开，不占用最近工作流的名额。'
                  : kind === 'model'
                    ? supportsSets
                      ? '为底模保存一套或多套路径。每套可绑定完整管线，也能指定独立分件。'
                      : '选择底模类型和本地管线，或单独指定分件。'
                    : supportsSets
                      ? '每个目录对应一个「数据集」节点，可分别设置文本标签、重复次数和增强。'
                      : '保存图片目录和文本标签等设置。'
              }}
            </p>
            <button v-if="!query" class="outline empty-action" @click="create()">
              <Plus :size="16" />
              {{ workflow ? '保存此画布' : '创建' + title + '条目' }}
            </button>
            <button v-if="query" class="outline" @click="query = ''">清除搜索</button>
          </div>
        </div>
      </template>
    </section>
    <template v-if="available" #footer>
      <template v-if="!workflow">
        <div class="shelf-target">
          <div class="target-choice">
            目标节点
            <select aria-label="目标节点" v-model="target" :disabled="pending">
              <option v-for="t in targets" :key="t.id" :value="t.id">{{ t.name }}</option>
              <option value="">新建{{ kind === 'model' ? '底模组件' : '数据集' }}节点</option>
            </select>
          </div>
          <span v-if="shared > 1" class="shelf-warn">影响 {{ shared }} 个训练目标</span>
          <label v-if="host?.kind === 'subset'">
            <input type="checkbox" v-model="directoryOnly" :disabled="pending" />
            只替换目录
          </label>
          <span v-if="different" class="shelf-warn">会切换到 {{ different }} 并恢复相应的底模草稿</span>
        </div>
        <button
          v-if="multiData && row"
          class="outline batch-action"
          :disabled="pending || !!row.issues.length"
          :title="
            row.issues.length
              ? '请先修复失效的数据集'
              : empty
                ? '填入空白节点并连接其余数据集'
                : append
                  ? '追加到「数据集处理」的输入末尾，可一次撤销'
                  : '新建「数据集处理」并连接全部数据集，保留现有节点'
          "
          @click="apply(row, false, choiceIndex, true)"
        >
          <Plus :size="16" />
          {{ empty ? '接入整组' : append ? '添加全部数据集' : '新建整组数据集' }}
        </button>
        <button
          class="primary"
          :disabled="pending || !choice || !!choice.issues.length"
          @click="row && apply(row, directoryOnly, choiceIndex)"
        >
          <ArrowUpRight />
          {{ action }}
        </button>
      </template>
      <template v-else>
        <span class="shelf-current" :title="doc.name">当前画布　{{ doc.name }}</span>
        <div class="grow" />
        <button :disabled="pending || !graph" class="outline" @click="row && revise(row, 'update')">
          用当前画布更新
        </button>
        <button class="primary" :disabled="pending || !graph" @click="row && apply(row, false)">
          <FolderInput />
          打开工作流
        </button>
      </template>
    </template>
    <EntryForm v-if="form" :initial="form" @close="form = undefined" @saved="saved($event.id)" />
    <Modal
      v-if="removing"
      title="移除库中条目"
      class="shelf-confirm"
      @close="!pending && (removing = undefined)"
    >
      <p>确认从资源库移除「{{ removing.name }}」？本机模型文件、图片、当前画布和历史任务均会保留。</p>
      <template #footer>
        <button :disabled="pending" @click="removing = undefined">取消</button>
        <button class="danger" :disabled="pending" @click="remove">确认移除</button>
      </template>
    </Modal>
  </Modal>
</template>
