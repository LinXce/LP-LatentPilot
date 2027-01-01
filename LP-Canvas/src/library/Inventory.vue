<script setup lang="ts">
import { tx, messageMap } from '../i18n/core.ts'
import { computed } from 'vue'
import { ScanSearch } from '@lucide/vue'
import { available } from './state'
import DatasetPreviewButton from './DatasetPreviewButton.vue'
import { useInspection, type Inspection } from './inspection'
const props = defineProps<Inspection>()
defineEmits<{ select: [index: number] }>()
const {
  entries,
  index: selected,
  current,
  invalid,
  busy,
  batch,
  scanningAll,
  interruption,
  summary,
  check,
  cancel,
} = useInspection(props)
const report = computed(() => current.value?.report)
const partNames: Record<string, string> = messageMap({
  transformer: '主模型',
  dit: '主模型',
  text_encoder: '文本编码器',
  tokenizer: '分词器',
  vae: 'VAE',
})
function bytes(n: number) {
  return n >= 2 ** 30 ? (n / 2 ** 30).toFixed(2) + ' GiB' : (n / 2 ** 20).toFixed(1) + ' MiB'
}
</script>
<template>
  <div class="inventory">
    <DatasetPreviewButton v-if="!row && kind === 'dataset'" :params="payload" />
    <button v-if="!invalid.has(selected)" class="outline" :disabled="busy || !available" @click="check()">
      <ScanSearch :size="15" />
      {{
        busy && !scanningAll
          ? tx('正在检查…')
          : kind === 'model'
            ? tx('检查本地分件')
            : tx('检查图片与文本标签')
      }}
    </button>
    <button v-if="entries.length > 1" class="outline" :disabled="busy || !available" @click="check(true)">
      {{ kind === 'model' ? tx('检查全部路径组') : tx('检查全部数据集') }}
    </button>
    <button v-if="busy && scanningAll" class="outline" @click="cancel">{{ tx('停止检查') }}</button>
    <div class="inventory-total" v-if="batch" role="status">
      {{ tx('已检查 {0} / {1}', summary.done, entries.length) }}
      <template v-if="kind === 'dataset'">{{ tx('· {0} 张图片', summary.images) }}</template>
      <span v-if="summary.failed.length" class="error">
        {{ tx('· {0} 项需处理', summary.failed.length) }}
        <button v-for="i in summary.failed" :key="i" :title="entries[i].name" @click="$emit('select', i)">
          {{ entries[i].name }}
        </button>
      </span>
      <span v-else-if="summary.done === entries.length">{{ tx('· 全部通过') }}</span>
    </div>
    <p v-if="interruption" :class="{ error: !interruption.cancelled }" role="alert">
      {{ interruption.cancelled ? tx('已停止检查') : interruption.error }}
    </p>
    <p v-else-if="current?.error && !invalid.has(selected)" class="error" role="alert">
      {{ current.error }}
    </p>
    <div v-else-if="report" role="status">
      <template v-if="report.images !== undefined">
        {{
          tx(
            '{0} 张图片 · {1}',
            report.images,
            report.caption_format === 'fixed' ? tx('使用固定提示词') : tx('文本标签已配对'),
          )
        }}
      </template>
      <template v-else-if="report.missing?.length">
        {{ tx('本机缺少 {0} 项，未下载', report.missing.length) }}
        <span v-if="report.missing_bytes">{{ tx('· 共 {0}', bytes(report.missing_bytes)) }}</span>
        <details>
          <summary>{{ tx('查看缺件') }}</summary>
          <div v-for="s in report.missing" :key="s">{{ s }}</div>
        </details>
      </template>
      <template v-else>{{ tx('已找到本地分件。权重内容由训练预检核验。') }}</template>
      <details
        class="part-files"
        v-if="report.files && Object.values(report.files).some((paths) => paths.length)"
      >
        <summary>{{ tx('查看本机分件路径') }}</summary>
        <template v-for="(paths, k) in report.files" :key="k">
          <strong v-if="paths.length">{{ partNames[k] ?? k }}</strong>
          <div v-for="file in paths" :key="file">{{ file }}</div>
        </template>
      </details>
    </div>
  </div>
</template>
<style scoped>
.inventory {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 9px;
  font-size: 13px;
}
.inventory [role='status'],
.inventory p {
  flex: 1 1 160px;
  overflow-wrap: anywhere;
  font-size: 12px;
  color: var(--muted);
  margin: 0;
}
.inventory .inventory-total {
  flex: 1 0 100%;
  background: var(--panel);
  padding: 7px 9px;
  line-height: 1.6;
}
.inventory-total button {
  display: inline;
  max-width: 100%;
  min-height: unset;
  height: auto;
  color: inherit;
  font-size: 12px;
  padding: 0 5px;
  text-decoration: underline;
  white-space: normal;
  overflow-wrap: anywhere;
}
.inventory .error {
  color: var(--error);
}
.part-files strong {
  display: block;
  color: var(--fg);
  margin: 8px 0 3px;
}
.part-files div {
  font: 12px/1.55 var(--mono);
  user-select: text;
}
.inventory summary {
  cursor: pointer;
  color: var(--a);
}
</style>
