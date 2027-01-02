<script setup lang="ts">
import { datasetName } from '../library/datasetNames'
import { tx } from '../i18n/core.ts'
import { errorMessage } from '../format'
import { computed, ref, watch } from 'vue'
import { Pencil } from '@lucide/vue'
import { doc, edit, readonly } from '../flow/editor'
import { fieldInput, fieldKeydown, rejection, setField } from '../flow/fields'
import { assignValidation, previousSplit, roleKey, validationGroups } from '../flow/validationMode'
import type { Block, Value } from '../flow/types'
import { resolved } from '../flow/resources'
import { notify, specs } from '../client'
import ModeButtons from './ModeButtons.vue'
import Modal from './Modal.vue'
const props = defineProps<{
  node: Block
  name: string
  value: Value
  controlId: string
  disabled?: boolean
  compact?: boolean
}>()
defineEmits<{ change: [e: Event]; focus: [] }>()
const role = computed(() => props.name === roleKey)
const groups = computed(() => validationGroups(doc.value, props.node, specs.value))
const group = computed(() => (groups.value.length === 1 ? groups.value[0] : undefined))
const independent = computed(() => (role.value ? !!props.value : groups.value.some((g) => g.held.length)))
const choices = computed(() =>
  role.value
    ? [
        { key: 'ratio', label: tx('参与训练'), hint: tx('此目录可参加训练') },
        { key: 'folder', label: tx('仅用于验证'), hint: tx('不将此目录的图片用于训练') },
      ]
    : [
        {
          key: 'ratio',
          label: props.compact ? tx('比例') : tx('按比例'),
          name: tx('按比例'),
          hint: tx('从训练目录划出验证集，0 关闭'),
        },
        {
          key: 'folder',
          label: props.compact ? tx('目录') : tx('独立目录'),
          name: tx('独立目录'),
          hint: tx('指定只用于验证的数据集目录'),
        },
      ],
)
const selecting = ref('')
const selected = ref<string[]>([])
const error = ref('')
const folders = computed(() => group.value?.folders ?? [])
const returning = computed(() =>
  folders.value.filter((row) => row.held && !selected.value.includes(row.source.id)),
)
const valid = computed(
  () =>
    selecting.value === 'ratio' ||
    (selected.value.length > 0 && selected.value.length < folders.value.length),
)
function choose(mode: string) {
  if (props.disabled || readonly.value) return
  const folder = mode === 'folder'
  if (folder === independent.value && (role.value || !folder)) return
  if (!groups.value.length && role.value) {
    setField(props.node, roleKey, folder)
    return
  }
  if (!group.value) {
    notify(
      groups.value.length
        ? tx('此参数由多个数据集处理节点共用，请先拆分需要单独设置的分支。')
        : tx('请先连接「数据集处理」和两个数据集目录。'),
    )
    return
  }
  const view = group.value
  if (!role.value && folder && view.folders.length < 2) {
    notify(tx('使用独立验证目录需要至少两个数据集，请先连接到同一个「数据集处理」。'))
    return
  }
  error.value = ''
  if (role.value) {
    selected.value = view.folders
      .filter((f) => (f.role.id === props.node.id ? folder : f.held))
      .map((f) => f.source.id)
    if (selected.value.length === view.folders.length) {
      notify(tx('至少需保留一个训练目录，请先接入其他数据集。'))
      return
    }
    if (folder && !previousSplit(view.owner)) {
      apply()
      return
    }
  } else selected.value = folder ? [...view.held] : []
  selecting.value = selected.value.length || folder ? 'folder' : 'ratio'
}
function apply() {
  const view = group.value
  if (!view || readonly.value || props.disabled) return
  try {
    const change = assignValidation(doc.value, view, selected.value)
    if (change) edit(change)
    selecting.value = ''
  } catch (e) {
    if (!selecting.value) notify(e)
    else error.value = errorMessage(e)
  }
}
watch(doc, () => {
  selecting.value = ''
})
</script>
<template>
  <div class="validation-setting" :class="{ compact }">
    <span v-if="compact && !role" class="validation-label">{{ tx('验证') }}</span>
    <ModeButtons
      class="validation-mode"
      :choices="choices"
      :title="role ? tx('数据集用途') : tx('验证集来源')"
      :active="independent ? 'folder' : 'ratio'"
      :compact="compact"
      :disabled="disabled || readonly"
      :id="role || independent ? controlId : undefined"
      :tabindex="role || independent ? -1 : undefined"
      @choose="choose"
    />
    <template v-if="!role">
      <button
        v-if="independent"
        type="button"
        class="held-count"
        :disabled="disabled || readonly"
        @click="choose('folder')"
        :aria-label="tx('编辑独立验证目录')"
        :title="tx('编辑独立验证目录')"
      >
        {{ group ? group.held.length + (compact ? tx(' 个') : tx(' 个目录')) : tx('多分支') }}
        <Pencil :size="12" />
      </button>
      <input
        v-else
        type="number"
        step="any"
        min="0"
        max="1"
        :aria-label="tx('验证集比例')"
        @input="fieldInput($event, node, name, value)"
        :id="controlId"
        :value="value"
        :disabled="disabled || readonly"
        @focus="$emit('focus')"
        :aria-invalid="rejection(node, name) ? true : undefined"
        @keydown="fieldKeydown($event, node, name, value)"
        @change="$emit('change', $event)"
      />
    </template>
  </div>
  <Teleport to="body">
    <Modal
      v-if="selecting && group"
      class="choose-holdout"
      :title="selecting === 'folder' ? tx('选择独立验证目录') : tx('切换为按比例划分')"
      @close="selecting = ''"
    >
      <template v-if="selecting === 'folder'">
        <p>{{ tx('选中的目录只用于验证。至少保留一个未选中的训练目录。') }}</p>
        <label v-for="(entry, i) in folders" :key="entry.source.id" class="directory">
          <input type="checkbox" v-model="selected" :value="entry.source.id" @change="error = ''" />
          <span>
            {{
              datasetName(String(entry.source.params['data.directory'] ?? ''), entry.source.dataset_id) ||
              entry.source.label ||
              tx('数据集 {0}', i + 1)
            }}
            <small>
              {{ resolved(String(entry.source.params['data.directory'] ?? '')) || tx('尚未绑定目录') }}
            </small>
          </span>
        </label>
        <p v-if="previousSplit(group.owner)">
          {{ tx('将暂停按比例划分，并保留原比例 {0}。', previousSplit(group.owner)) }}
        </p>
      </template>
      <p v-if="returning.length" class="reassign">
        {{ tx('以下目录将重新参与训练。') }}
        <span v-for="entry in returning" :key="entry.source.id">
          {{
            resolved(String(entry.source.params['data.directory'] ?? '')) ||
            entry.source.label ||
            tx('数据集 {0}', folders.indexOf(entry) + 1)
          }}
        </span>
      </p>
      <p v-if="selecting === 'ratio'">
        {{
          previousSplit(group.owner)
            ? tx('恢复验证集比例 {0}。', previousSplit(group.owner))
            : tx('当前比例为 0，填写大于 0 且小于 1 的比例后启用验证。')
        }}
      </p>
      <p v-if="error" role="alert" class="error">{{ error }}</p>
      <template #footer>
        <button class="outline" @click="selecting = ''">{{ tx('取消') }}</button>
        <button class="primary" :disabled="!valid || readonly" @click="apply">{{ tx('确认切换') }}</button>
      </template>
    </Modal>
  </Teleport>
</template>
<style scoped>
.validation-setting {
  display: flex;
  align-items: center;
  gap: 7px;
  min-width: 0;
}
.validation-setting input {
  flex: 1;
  min-width: 0;
}
.compact.validation-setting {
  width: 100%;
  gap: 3px;
  font-size: 11.5px;
}
.compact input {
  background: transparent;
  text-align: right;
  appearance: textfield;
  width: 0;
  min-width: 0;
  padding: 2px 1px;
  font-size: 13px;
  border: 0;
}
.compact input::-webkit-inner-spin-button {
  appearance: none;
}
.compact input:focus {
  background: var(--surface);
}
.validation-mode:not(.compact) :deep(button) {
  padding-inline: 7px;
}
.validation-label {
  flex: none;
}
.held-count {
  padding: 2px 3px;
  gap: 4px;
  white-space: nowrap;
  font-size: 12px;
  color: var(--a);
  overflow: hidden;
  text-overflow: ellipsis;
}
.choose-holdout {
  width: min(455px, 95vw);
}
.choose-holdout p {
  margin: 6px 0 12px;
  line-height: 1.6;
}
.directory {
  display: flex;
  align-items: center;
  gap: 9px;
  padding: 10px;
  cursor: pointer;
  border-bottom: 1px solid var(--line);
  overflow-wrap: anywhere;
}
.directory:has(:checked) {
  color: var(--a);
  background: var(--raised);
}
.directory small,
.reassign span {
  display: block;
  font-size: 12px;
  overflow-wrap: anywhere;
}
.reassign {
  color: var(--warning, var(--fg));
}
</style>
