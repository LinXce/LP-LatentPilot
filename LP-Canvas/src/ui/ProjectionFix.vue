<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { ArrowRight, ListChecks } from '@lucide/vue'
import { snapshot } from '../client'
import { errorMessage } from '../format'
import { finishDraftInput } from '../flow/draftInput'
import { activePage, doc, edit } from '../flow/editor'
import { canAdjustChecked, preflight } from '../flow/preflight'
import { previewProjectionFix } from '../flow/projectionFix'
import type { Params } from '../flow/types'
import { busy } from '../run/submission'

const props = defineProps<{ adjustment: Params }>()
const preview = computed(() => {
  if (!canAdjustChecked.value) return { error: tx('当前目标或引擎已变化，请重新预检。') }
  try {
    return { result: previewProjectionFix(doc.value, snapshot.value, props.adjustment) }
  } catch (cause) {
    return { error: errorMessage(cause) }
  }
})
function apply() {
  const ready = preview.value.result
  finishDraftInput()
  if (!ready || ready !== preview.value.result || busy.value || activePage.value.saving) return
  // This is a new configuration. Even a preflight-and-run request needs a
  // separate explicit submission after the user reviews the new result.
  if (edit({ nodes: ready.next.nodes, edges: ready.next.edges }))
    void preflight('train', doc.value.target, 'inspect')
}
</script>

<template>
  <section class="projection-fix summary-strip" :aria-label="tx('底模精度调整')">
    <p v-if="preview.error">{{ preview.error }}</p>
    <template v-else-if="preview.result">
      <strong>{{ tx('建议调整') }}</strong>
      <div class="diff" v-for="row in preview.result.changes" :key="row.owner + row.key">
        <span>{{ row.title }}</span>
        <span>{{ row.before }}</span>
        <ArrowRight :size="14" aria-hidden="true" />
        <b>{{ row.after }}</b>
      </div>
      <footer>
        <small>{{ tx('仅修改上列设置，可一次撤销。预检通过后由你确认运行。') }}</small>
        <button class="primary" :disabled="activePage.saving || busy" @click="apply">
          <ListChecks :size="16" />
          {{ tx('应用并重新预检') }}
        </button>
      </footer>
    </template>
  </section>
</template>

<style scoped>
.projection-fix {
  display: grid;
  gap: 8px;
  padding: 12px;
  margin: 12px 0;
  font-size: 13px;
  line-height: 1.5;
}
.diff {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) 14px minmax(0, 1fr);
  align-items: center;
  gap: 8px;
  overflow-wrap: anywhere;
}
b,
strong {
  color: var(--a);
}
footer {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 10px;
  align-items: center;
  border-top: 1px solid var(--line);
  padding-top: 10px;
}
small {
  color: var(--muted);
  font-size: 12px;
}
@media (max-width: 550px) {
  .diff {
    grid-template-columns: 1fr 14px 1fr;
    gap: 3px 8px;
  }
  .diff span:first-child {
    grid-column: 1 / -1;
    color: var(--muted);
    font-size: 12px;
  }
  .diff + .diff {
    border-top: 1px solid var(--line);
    padding-top: 7px;
  }
  footer button {
    width: 100%;
    justify-content: center;
  }
}
</style>
