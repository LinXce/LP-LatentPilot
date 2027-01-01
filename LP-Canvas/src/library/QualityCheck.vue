<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, onScopeDispose, ref, watch } from 'vue'
import { Pause, Play, ScanSearch } from '@lucide/vue'
import { api } from '../http'
import { message } from './state'
import { issues, type Filter, type Page } from './gallery'
import ParamSelect from '../ui/ParamSelect.vue'

const props = defineProps<{ page: Page; state: Filter; busy: boolean }>()
const emit = defineEmits<{ checked: []; filter: [state: Filter] }>()
const running = ref(false)
const paused = ref(false)
const scanned = ref(0)
const total = ref(0)
const error = ref('')
const done = ref(false)
let disposed = false
onScopeDispose(() => {
  disposed = true
})
const label = computed(() =>
  running.value ? (paused.value ? tx('正在暂停') : tx('暂停')) : paused.value ? tx('继续') : tx('质量检查'),
)
watch(
  () => done.value && !props.busy && !props.page.quality,
  (reload) => {
    if (reload) {
      done.value = false
      emit('checked')
    }
  },
)
async function start() {
  if (running.value) {
    paused.value = true
    return
  }
  const key = props.page.key
  paused.value = false
  running.value = true
  error.value = ''
  try {
    while (!disposed && !paused.value && !props.page.quality) {
      const progress = await api<{ scanned: number; total: number; done: boolean }>(
        '/library/gallery/' + key + '/quality',
        {},
      )
      if (disposed) return
      scanned.value = progress.scanned
      total.value = progress.total
      if (progress.done) {
        done.value = true
        return
      }
    }
  } catch (e) {
    error.value = message(e)
    paused.value = true
  } finally {
    running.value = false
  }
}
</script>

<template>
  <ParamSelect
    v-if="page.quality"
    class="quality-choice"
    :aria-label="tx('按质量检查结果筛选')"
    :value="state in issues ? state : 'all'"
    @change="emit('filter', ($event.target as HTMLSelectElement).value as Filter)"
  >
    <option value="all">{{ tx('检查结果 · 全部') }}</option>
    <option v-for="(label, issue) in issues" :key="issue" :value="issue">
      {{ label }} · {{ page.counts[issue] }}
    </option>
  </ParamSelect>
  <button
    v-else
    type="button"
    class="outline quality-action"
    @click="start"
    :disabled="running && paused"
    :title="error || tx('按目录检查重复图片、尺寸、可读性和标签文件。只读，可随时暂停。')"
  >
    <component :is="running ? Pause : paused ? Play : ScanSearch" :size="15" />
    {{ label }}
    <span v-if="total">{{ scanned }}/{{ total }}</span>
  </button>
  <span class="quality-error" role="alert" v-if="error">{{ error }}</span>
</template>

<style scoped>
.quality-choice {
  width: min(44%, 154px);
  color: var(--a);
  font-size: 13px;
}
.quality-action {
  font-size: 13px;
  gap: 5px;
}
.quality-error {
  flex-basis: 100%;
  font-size: 12px;
  color: var(--error);
}
</style>
