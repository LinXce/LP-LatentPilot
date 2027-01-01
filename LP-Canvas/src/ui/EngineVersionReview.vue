<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref } from 'vue'
import { CircleCheck, FileCheck2, Save } from '@lucide/vue'
import { activePage } from '../flow/editor'
import { modified } from '../flow/pages'
import { acceptCheckedEngine, engineReview } from '../flow/preflight'
import { available } from '../library/state'
import { saveWorkflow } from '../library/workflowSave'
import { busy, pending } from '../run/submission'

const props = defineProps<{ expired: boolean; multiple: boolean; filtered: boolean | undefined }>()
defineEmits<{ parameters: [defaultsOnly: boolean] }>()
const locked = computed(() => busy.value || !!pending.value || activePage.value.saving)
const saved = computed(() => !!activePage.value.binding && !modified(activePage.value))
const error = ref('')

function update() {
  if (locked.value || props.expired) return
  if (!acceptCheckedEngine()) error.value = tx('当前预检已失效，请重新预检。')
}
async function save() {
  if (!engineReview.value?.updated || locked.value || !available.value) return
  error.value = ''
  error.value = (await saveWorkflow()) ?? ''
}
</script>
<template>
  <section v-if="engineReview" class="engine-review inset-panel" :aria-label="tx('工作流引擎版本')">
    <div class="version-note" aria-live="polite">
      <template v-if="engineReview.updated">
        <strong>
          <CircleCheck :size="15" />
          {{ tx('已更新至 {0}', engineReview.current) }}
        </strong>
        <span v-if="saved">{{ tx('已保存到本地工作流。') }}</span>
        <span v-else>{{ tx('已更新草稿。保存会写入当前工作流的所有修改。') }}</span>
      </template>
      <template v-else>
        <strong>
          {{ tx('工作流 {0} ·', engineReview.source) }}
          <span>{{ tx('本次预检 {0}', engineReview.current) }}</span>
        </strong>
        <span>{{ tx('仅更新工作流的引擎版本记录，保留已填写的参数。') }}</span>
        <span v-if="multiple">{{ tx('本次仅检查所选任务，版本记录适用于整个工作流。') }}</span>
      </template>
      <span v-if="error" class="error" role="alert">{{ error }}</span>
    </div>
    <template v-if="!engineReview.updated">
      <button v-if="filtered !== undefined" @click="$emit('parameters', !filtered)">
        {{ filtered ? tx('查看全部参数') : tx('查看引擎默认值') }}
      </button>
      <button class="outline" :disabled="expired || locked" @click="update">
        <FileCheck2 :size="15" />
        {{ tx('更新版本记录') }}
      </button>
    </template>
    <button v-else-if="available && !saved" class="outline" :disabled="locked" @click="save">
      <Save :size="15" />
      {{ activePage.saving ? tx('正在保存…') : tx('保存工作流') }}
    </button>
  </section>
</template>
<style scoped>
.engine-review {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px 10px;
  margin-bottom: 12px;
  padding: 10px 12px;
  background: var(--surface);
  font-size: 13px;
}
.version-note {
  display: grid;
  flex: 1 1 295px;
  gap: 3px;
  min-width: 0;
  color: var(--muted);
  overflow-wrap: anywhere;
}
.version-note strong {
  color: var(--fg);
}
.version-note strong span {
  display: inline-block;
  max-width: 100%;
}
.version-note svg {
  vertical-align: -2px;
  margin-right: 5px;
  color: var(--a);
}
.engine-review button {
  padding: 6px 9px;
  color: var(--a);
}
.engine-review button.outline {
  border-color: var(--border);
}
</style>
