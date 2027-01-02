<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { branchIndex, users } from '../flow/branches'
import { computed, ref, nextTick, onMounted, defineAsyncComponent } from 'vue'
import {
  AlertCircle,
  ArrowLeft,
  ArrowUpRight,
  CircleCheck,
  LibraryBig,
  Settings2,
  Plus,
  WandSparkles,
} from '@lucide/vue'
import { notify, online, snapshot, specs } from '../client'
import { doc, edit, readonly, returnToEditor } from '../flow/editor'
import { linkCount } from '../flow/workflowLinks'
import { canLink, matchLocal } from '../flow/workflowTransfer'
import { fieldsFor, setField } from '../flow/fields'
import { selection } from '../flow/graph'
import { display, label } from '../flow/labels'
import { canPreview, hasRejectedInput } from '../flow/preflight'
import { canSubmit } from '../run/submission'
import { pendingBatch } from '../run/batchQueue'
import { available, showLibrary } from '../library/state'
import {
  targets,
  previews,
  runTarget,
  prepareOpen,
  startOpen,
  review,
  attention,
  focusSetting,
  reviewOrCheck,
  selectTarget,
} from './setup'
import QuickSettings from './QuickSettings.vue'
import TrialSettings from './TrialSettings.vue'
import SliderSetup from './SliderSetup.vue'
import { trackDraftInput } from '../flow/draftInput'
import PathPicker from './PathPicker.vue'
import Modal from './Modal.vue'

const emit = defineEmits<{ service: [] }>()
const invalid = ref(false)
const BatchTraining = defineAsyncComponent(() => import('./BatchTraining.vue'))
const TrainingChoices = defineAsyncComponent(() => import('./TrainingChoices.vue'))
const choosing = ref(false)
const chooseButton = ref<HTMLButtonElement>()
async function openChoices() {
  if (document.activeElement instanceof HTMLElement) document.activeElement.blur()
  await nextTick()
  if (!prepareOpen.value || invalid.value || readonly.value || runTarget.value?.kind !== 'train') return
  if (hasRejectedInput(runTarget.value.id)) return notify(tx('请先修正未能写入的参数，再自动选参。'))
  choosing.value = true
}
async function backFromChoices() {
  choosing.value = false
  await nextTick()
  chooseButton.value?.focus()
}
const batch = ref(false)
const canBatch = computed(
  () =>
    available.value && canSubmit.value && snapshot.value.capabilities.features.includes('batch_training'),
)
async function openBatch() {
  if (document.activeElement instanceof HTMLElement) document.activeElement.blur()
  await nextTick()
  if (!prepareOpen.value || !canBatch.value) return
  if (!pendingBatch.value && (invalid.value || !runTarget.value || hasRejectedInput(runTarget.value.id)))
    return
  batch.value = true
}
const links = computed(() => linkCount(doc.value))
const matching = ref(false)
async function rebind() {
  if (matching.value || readonly.value) return
  const before = doc.value
  matching.value = true
  try {
    const result = await matchLocal(before)
    if (!prepareOpen.value || readonly.value) return
    if (before !== doc.value) throw Error(tx('当前工作流已更改，请重新匹配'))
    if (result.matched) edit({ nodes: result.flow.nodes })
  } catch (error) {
    notify(error)
  } finally {
    matching.value = false
  }
}
const resources = computed(() =>
  review.value.filter(
    (r) =>
      r.path !== undefined || (r.node.kind === 'slider' && r.node.version === specs.value.slider?.version),
  ),
)
const tasks = computed(() => (targets.value.length ? targets.value : previews.value))
const preview = computed(() => runTarget.value?.kind === 'preview')
const config = computed(() => selection(doc.value, runTarget.value).map(display).join(' · '))
const options = computed(() => review.value.filter((r) => r.issues.length && !resources.value.includes(r)))
const canCheck = computed(
  () =>
    online.value &&
    snapshot.value.capabilities.features.includes('checks') &&
    (!preview.value || canPreview.value),
)
function openStart() {
  prepareOpen.value = false
  startOpen.value = 'templates'
}
function service() {
  prepareOpen.value = false
  emit('service')
}
function changeTarget(e: Event) {
  selectTarget((e.target as HTMLSelectElement).value)
}
onMounted(() => {
  const dialog = document.querySelector<HTMLDialogElement>('dialog.prepare[open]')
  if (!dialog) return
  const first =
    dialog.querySelector<HTMLElement>(
      '.prepare-flow select, .resource-row .choose-path:not(:disabled), .empty button',
    ) ?? dialog.querySelector<HTMLElement>('.quick input:enabled, .quick select:enabled, .node-link')
  first?.focus()
})
const pendingNames = ref<Record<string, string>>({})
function editName(id: string, e: KeyboardEvent) {
  if (e.isComposing || !Object.hasOwn(pendingNames.value, id)) return
  e.preventDefault()
  if (e.key === 'Escape') delete pendingNames.value[id]
  else commitName(id)
}
function commitName(id: string) {
  const node = branchIndex(doc.value).byId.get(id)
  const value = pendingNames.value[id]
  if (!node || value === undefined) return
  delete pendingNames.value[id]
  const name = value.trim() || undefined
  if (name !== node.params['output.name']) setField(node, 'output.name', name)
}
async function confirm() {
  if (document.activeElement instanceof HTMLElement) document.activeElement.blur()
  await nextTick()
  if (prepareOpen.value && !invalid.value && canCheck.value && runTarget.value) reviewOrCheck()
}
</script>
<template>
  <BatchTraining v-if="batch" @back="batch = false" @close="prepareOpen = false" />
  <TrainingChoices v-else-if="choosing" @back="backFromChoices" @close="prepareOpen = false" />
  <Modal
    v-else
    class="prepare"
    :data-unsaved="invalid || undefined"
    :title="tx('训练准备')"
    @close="prepareOpen = false"
  >
    <div class="prepare-flow summary-strip">
      <strong :title="doc.name">{{ doc.name }}</strong>
      <span v-if="runTarget">{{ preview ? tx('仅预览数据') : config }}</span>
      <button
        v-if="
          runTarget?.kind === 'train' &&
          !readonly &&
          snapshot.capabilities.features.includes('training_choices')
        "
        ref="chooseButton"
        class="outline auto-choose"
        :disabled="invalid || matching"
        @click="openChoices"
      >
        <WandSparkles :size="14" />
        {{ tx('自动选参') }}
      </button>
      <select
        v-if="tasks.length > 1"
        :aria-label="tx('选择本次目标')"
        :value="runTarget?.id || ''"
        @change="changeTarget"
      >
        <option disabled value="">{{ tx('选择本次目标') }}</option>
        <option v-for="(t, i) in tasks" :key="t.id" :value="t.id">
          {{ t.label || (targets.length ? tx('训练 ') : tx('预览 ')) + (i + 1) }}
        </option>
      </select>
    </div>
    <div v-if="links.count" class="links-notice">
      <div>
        <strong>{{ tx('当前工作流有 {0} 项路径待绑定', links.count) }}</strong>
        <p>{{ tx('从本机资源库选择对应条目，或手动选择路径。重新匹配只补充同名资源，保留已选路径。') }}</p>
      </div>
      <button
        v-if="links.matchable"
        class="outline"
        :disabled="matching || !canLink() || readonly"
        @click="rebind"
      >
        {{ matching ? tx('匹配中…') : tx('重新匹配') }}
      </button>
    </div>
    <div v-if="!runTarget" class="empty">
      <h3>{{ tasks.length ? tx('先选择一个目标') : tx('还没有可执行的节点') }}</h3>
      <p v-if="tasks.length">{{ tx('只检查所选目标和它连接的上游节点。不同分支分别提交。') }}</p>
      <template v-else>
        <p>
          {{
            tx(
              '可以从模板开始，或回到画布，将训练模型和训练数据接入「训练任务」，再把右侧的「保存」连到「权重输出」。只看图片时，把「数据集处理」接到「预处理预览」。',
            )
          }}
        </p>
        <button class="outline" @click="openStart">
          <Plus :size="15" />
          {{ tx('从模板开始') }}
        </button>
      </template>
    </div>
    <template v-else>
      <div class="headline">
        <h3>{{ tx('资源与输出') }}</h3>
        <span class="review-state" role="status" :class="{ alert: attention.length }">
          <component :is="attention.length ? AlertCircle : CircleCheck" :size="15" />
          {{ attention.length ? tx('{0} 项待核对', attention.length) : tx('已填写，待引擎检查') }}
        </span>
      </div>
      <div
        v-for="row in resources"
        :key="row.node.id + ':' + row.path"
        class="resource-row"
        role="group"
        :aria-label="row.title"
        :data-resource="row.node.id"
      >
        <div class="path-head">
          <button
            type="button"
            class="node-link"
            :title="tx('定位{0}的参数', row.title)"
            @click="focusSetting(row.node.id, row.path)"
          >
            {{ row.title }}
            <ArrowUpRight :size="13" />
          </button>
          <small v-if="users(doc, row.node.id).length > 1">{{ tx('多分支共享') }}</small>
        </div>
        <SliderSetup v-if="row.node.kind === 'slider'" :node="row.node" />
        <PathPicker
          v-else
          :field="row.path!"
          :host="row.node"
          :value="row.node.params[row.path!]"
          :control-id="'setup-' + row.node.id"
          :control-label="row.title"
          @change="setField(row.node, row.path!, $event)"
        />
        <button
          v-if="available && ['model', 'subset'].includes(row.node.kind)"
          class="use-library"
          @click="showLibrary(row.node.kind === 'model' ? 'model' : 'dataset', row.node.id)"
        >
          <LibraryBig :size="15" />
          {{ row.node.kind === 'model' ? tx('选模型') : tx('选数据集') }}
        </button>
        <label v-if="row.node.kind === 'output'" class="output-name" @input="trackDraftInput">
          {{ tx('输出名称') }}
          <input
            :value="pendingNames[row.node.id] ?? row.node.params['output.name']"
            :placeholder="String(fieldsFor(row.node)['output.name']?.default ?? '')"
            @input="pendingNames[row.node.id] = ($event.target as HTMLInputElement).value"
            @blur="commitName(row.node.id)"
            @keydown.enter="editName(row.node.id, $event)"
            @keydown.esc="editName(row.node.id, $event)"
          />
        </label>
        <div v-for="(item, i) in row.issues" :key="i" class="path-issue">
          <button @click="focusSetting(row.node.id, item.field)">
            {{ item.message }}
            <ArrowUpRight :size="13" />
          </button>
        </div>
      </div>
      <div v-if="options.length" class="issues">
        <template v-for="row in options" :key="row.node.id">
          <button v-for="(item, i) in row.issues" :key="i" @click="focusSetting(row.node.id, item.field)">
            <span>
              {{ row.title }} · {{ item.field ? label(item.field) + ' · ' : '' }}{{ item.message }}
            </span>
            <ArrowUpRight :size="13" />
          </button>
        </template>
      </div>
      <div class="headline">
        <h3>{{ preview ? tx('数据设置') : tx('常用参数') }}</h3>
        <button class="node-link" @click="focusSetting(runTarget.id)">
          <Settings2 :size="14" />
          {{ tx('完整参数') }}
        </button>
      </div>
      <QuickSettings v-model:invalid="invalid" />
      <TrialSettings
        v-if="!preview && !readonly && specs.checkpoint && specs.prompts && specs.sample"
        :target="runTarget.id"
        :key="runTarget.id"
        :invalid="invalid"
      />
      <p class="note">
        {{
          tx(
            '修改会同步到工作流，可撤销。点击名称可定位参数。{0}',
            preview ? tx('数据预览不会提交训练。') : tx('预检通过后需再次确认才会入队。'),
          )
        }}
      </p>
    </template>
    <template #footer>
      <button
        v-if="canBatch && (runTarget?.kind === 'train' || pendingBatch)"
        :disabled="invalid && !pendingBatch"
        class="outline"
        @click="openBatch"
      >
        <LibraryBig :size="16" />
        {{ pendingBatch ? tx('确认上次批量提交') : tx('批量训练') }}
      </button>
      <button v-if="!canCheck" class="offline" @click="service">
        {{ online ? tx('检查引擎版本') : tx('离线编辑 · 连接引擎') }}
      </button>
      <span class="grow" />
      <button class="outline" v-if="runTarget" :disabled="!canCheck || invalid" @click="confirm">
        {{ preview ? tx('预览数据') : tx('开始预检') }}
      </button>
      <button class="primary" @click="prepareOpen = false">
        <ArrowLeft :size="16" />
        {{ returnToEditor }}
      </button>
    </template>
  </Modal>
</template>
<style scoped>
.modal.prepare {
  width: min(94vw, 760px);
}
.links-notice {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 10px 14px;
  background: var(--active);
  color: var(--a);
  font-size: 13px;
}
.links-notice p {
  margin: 3px 0 0;
  color: var(--muted);
}
.prepare-flow,
.headline,
.review-state,
.path-head,
.output-name {
  display: flex;
  align-items: center;
  gap: 9px;
}
.prepare-flow {
  flex-wrap: wrap;
  padding: 12px 16px;
  font-size: 13px;
  color: var(--muted);
}
.prepare-flow .auto-choose {
  margin-left: auto;
  color: var(--a);
  background: var(--bg);
  border-color: var(--a);
  min-height: 30px;
  padding: 4px 10px;
}
.prepare-flow .auto-choose:not(:disabled):hover {
  background: var(--active);
}
.prepare-flow strong {
  max-width: 100%;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: var(--fg);
}
.prepare-flow select {
  margin-left: auto;
  max-width: 100%;
}
.headline {
  justify-content: space-between;
  margin: 18px 0 9px;
}
h3 {
  font-size: 14px;
  margin: 0;
}
button {
  font-size: 13px;
}
.review-state {
  font-size: 12px;
  color: var(--a);
  gap: 6px;
}
.resource-row {
  display: grid;
  grid-template-columns: 130px minmax(0, 1fr) 96px;
  column-gap: 12px;
  row-gap: 6px;
  align-items: center;
  border-top: 1px solid var(--line);
  padding: 10px 0;
}
.path-head {
  min-width: 0;
  align-items: flex-start;
  flex-direction: column;
  gap: 1px;
}
.path-head small {
  font-size: 11px;
  color: var(--muted);
}
.node-link,
.use-library,
.offline {
  color: var(--a);
  gap: 5px;
  padding: 4px 0;
  white-space: normal;
  overflow-wrap: anywhere;
  text-align: left;
}
.node-link svg {
  flex: none;
}
.use-library {
  background: var(--raised);
  padding: 7px;
}
.resource-row :deep(.pick-path) {
  min-width: 0;
}
.resource-row:has(.slider-setup) .path-head {
  align-self: start;
}
.output-name {
  grid-column: 2/3;
  font-size: 13px;
  color: var(--muted);
}
.output-name input {
  min-width: 0;
  flex: 1;
}
.path-issue {
  grid-column: 2/-1;
}
.issues,
.path-issue,
.review-state.alert {
  color: var(--warn);
}
.path-issue button,
.issues button {
  padding: 0;
  text-align: left;
  white-space: normal;
  color: inherit;
  font-size: 12px;
  line-height: 1.65;
  overflow-wrap: anywhere;
}
.issues {
  display: grid;
  justify-items: start;
  gap: 8px;
  border-radius: var(--radius);
  padding: 8px 12px;
  background: var(--warn-bg);
}
p.note {
  color: var(--muted);
  font-size: 12px;
  margin: 15px 0 0;
}
.empty {
  padding: 24px 0 8px;
}
@media (max-width: 620px) {
  .resource-row {
    grid-template-columns: minmax(0, 1fr) auto;
    gap: 6px;
  }
  .resource-row :deep(.pick-path),
  .slider-setup,
  .output-name,
  .path-issue {
    grid-column: 1/-1;
  }
  .use-library {
    grid-column: 2;
    grid-row: 1;
    padding: 4px 6px;
  }
  .path-head {
    flex-direction: row;
    align-items: center;
    gap: 5px;
  }
  .prepare-flow select {
    width: 100%;
  }
  .offline {
    flex-basis: 100%;
  }
}
</style>
