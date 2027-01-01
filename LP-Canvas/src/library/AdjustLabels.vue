<script setup lang="ts">
import { tx, messageMap } from '../i18n/core.ts'
import { computed, ref } from 'vue'
import { Plus, X } from '@lucide/vue'
import { validTag, type DatasetEdit, type TagChange } from '../flow/datasetEdits'
import ParamSelect from '../ui/ParamSelect.vue'

const props = defineProps<{ edits: DatasetEdit[]; layout: boolean }>()
const emit = defineEmits<{ change: [changes: DatasetEdit[]] }>()
const rules = computed(() => props.edits.filter((item): item is TagChange => 'action' in item))
const labels = messageMap({ add: '添加', remove: '移除', replace: '替换' })
const action = ref<keyof typeof labels>('add')
const tag = ref('')
const to = ref('')
const valid = computed(
  () =>
    validTag(tag.value.trim()) &&
    (action.value !== 'replace' || validTag(to.value.trim())) &&
    rules.value.length < 128,
)
function add() {
  if (!valid.value) return
  const row: TagChange =
    action.value === 'replace'
      ? { action: 'replace', tag: tag.value.trim(), to: to.value.trim() }
      : { action: action.value, tag: tag.value.trim() }
  emit('change', [...props.edits, row])
  tag.value = to.value = ''
}
</script>
<template>
  <div class="adjust-labels">
    <strong>{{ tx('整组标签 · {0} 条规则', rules.length) }}</strong>
    <small v-if="layout">{{ tx('布局 JSON 不支持批量更改标签。') }}</small>
    <template v-else>
      <small>{{ tx('按逗号分隔，逐项完整匹配。按下列顺序应用，区分大小写。') }}</small>
      <div class="rule-form">
        <ParamSelect
          :aria-label="tx('标签操作')"
          :value="action"
          @change="action = ($event.target as HTMLSelectElement).value as keyof typeof labels"
        >
          <option v-for="(text, key) in labels" :key="key" :value="key">{{ text }}</option>
        </ParamSelect>
        <input
          v-model="tag"
          :aria-label="tx('匹配标签')"
          :placeholder="tx('单个标签')"
          maxlength="256"
          @keydown.enter.stop.prevent="add"
        />
        <input
          v-if="action === 'replace'"
          v-model="to"
          :aria-label="tx('替换成')"
          :placeholder="tx('新标签')"
          maxlength="256"
          @keydown.enter.stop.prevent="add"
        />
        <button
          class="outline"
          type="button"
          :aria-label="tx('添加标签规则')"
          :disabled="!valid"
          @click="add"
        >
          <Plus :size="15" />
        </button>
      </div>
    </template>
    <div class="rule-list" v-if="rules.length">
      <div v-for="(rule, i) in rules" :key="i">
        <span>
          {{ labels[rule.action] }} · {{ rule.tag }} {{ rule.action === 'replace' ? ' → ' + rule.to : '' }}
        </span>
        <button
          type="button"
          :aria-label="tx('移除规则 {0}', i + 1)"
          @click="
            emit(
              'change',
              edits.filter((v) => v !== rule),
            )
          "
        >
          <X :size="14" />
        </button>
      </div>
    </div>
  </div>
</template>
<style scoped>
.adjust-labels {
  display: grid;
  gap: 7px;
  border-top: 1px solid var(--line);
  padding: 12px 0;
  margin-top: 10px;
  font-size: 13px;
}
small {
  color: var(--muted);
}
.rule-form,
.rule-list > div {
  display: flex;
  gap: 5px;
  align-items: center;
  justify-content: space-between;
}
.rule-form > * {
  min-width: 0;
}
.rule-form input {
  flex: 1;
  width: 0;
  min-width: 42px;
  padding: 5px;
}
.rule-form button {
  height: 32px;
  flex: 0 0 32px;
  padding: 0;
}
.rule-form > :first-child {
  width: 80px;
}
.rule-list {
  max-height: 152px;
  overflow: auto;
  overflow-wrap: anywhere;
}
.rule-list > div {
  padding: 3px 7px;
  background: var(--surface);
  border-bottom: 1px solid var(--line);
}
</style>
