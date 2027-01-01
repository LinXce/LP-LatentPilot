<script setup lang="ts">
import { tx, closeLabel } from '../i18n/core.ts'
import { errorMessage } from '../format'
import { ref, shallowRef, computed, watch, onMounted } from 'vue'
import { FileSearch, FileBox, FolderOutput, LoaderCircle } from '@lucide/vue'
import { api } from '../http'
import Modal from '../ui/Modal.vue'
import PathPicker from '../ui/PathPicker.vue'
import ParamSelect from '../ui/ParamSelect.vue'
import { models, type WeightSource, type WeightReport } from './state'
import WeightSummary from './WeightSummary.vue'
import WeightConvert from './WeightConvert.vue'

const props = defineProps<{ source: WeightSource }>()
defineEmits<{ close: [] }>()
const file = ref(props.source.ref ?? '')
const reference = ref<string>(props.source.run ? 'run' : (props.source.reference ?? 'auto'))
const error = ref(''),
  busy = ref(false),
  converting = ref(false)
const report = shallowRef<WeightReport>()
const ready = computed(() => !!(props.source.run || file.value) && !busy.value)
const request = computed(() => ({
  ...(props.source.run ? { run_id: props.source.run, asset: props.source.asset } : { ref: file.value }),
  reference: reference.value,
  ...(reference.value === 'local' ? { model: props.source.model } : {}),
}))
watch(request, () => {
  error.value = ''
  report.value = undefined
  converting.value = false
})
async function inspect() {
  if (!ready.value) return
  report.value = undefined
  error.value = ''
  busy.value = true
  try {
    report.value = await api<WeightReport>('/weights/inspect', request.value)
  } catch (e) {
    error.value = errorMessage(e)
  } finally {
    busy.value = false
  }
}
onMounted(() => {
  if (ready.value) void inspect()
})
</script>
<template>
  <Modal :title="tx('检查权重')" class="weight-inspector" :close-locked="busy" @close="$emit('close')">
    <div class="weight-source">
      <div v-if="source.run" class="run-source">
        <FileBox :size="18" />
        <strong :title="source.filename">{{ source.filename }}</strong>
      </div>
      <div v-else class="input-group">
        <label for="inspection-file">{{ tx('LoRA / LoKr 文件') }}</label>
        <PathPicker
          field="resume.weights"
          control-id="inspection-file"
          :control-label="tx('待检查权重')"
          :value="file"
          include-models
          :disabled="busy"
          @change="file = String($event ?? '')"
        />
      </div>
      <div class="input-group">
        <label for="inspection-model">{{ tx('核对目标') }}</label>
        <ParamSelect
          id="inspection-model"
          :value="reference"
          :disabled="busy"
          @change="reference = ($event.target as HTMLSelectElement).value"
        >
          <option v-if="source.run" value="run">{{ tx('本次任务的底模与参数') }}</option>
          <option value="auto">{{ tx('根据文件自动识别') }}</option>
          <option v-if="source.model" value="local">{{ tx('本地 DiT · {0}', source.title) }}</option>
          <option v-for="m in models" :key="m.id" :value="m.id">{{ tx('{0} · 标准结构', m.label) }}</option>
        </ParamSelect>
      </div>
      <button :class="report ? 'outline' : 'primary'" :disabled="!ready" @click="inspect">
        <LoaderCircle v-if="busy" class="spin" :size="15" />
        <FileSearch v-else :size="15" />
        {{ busy ? tx('正在核验') : report ? tx('重新检查') : tx('开始检查') }}
      </button>
    </div>
    <p v-if="error" role="alert" class="error">{{ error }}</p>
    <WeightSummary v-if="report" :key="report.signature" :report="report" />
    <div v-else class="weight-intro" role="status">
      <FileSearch :size="30" />
      <strong>
        {{ busy ? tx('正在读取投影结构和文件摘要') : tx('核对层名、尺寸、Rank、Alpha 与精度') }}
      </strong>
      <span>
        {{
          reference === 'local'
            ? tx('只核对所选路径组中的本地 DiT，缺失文件时会提示。')
            : tx('支持本地 .safetensors 文件。检查过程不加载到显卡，不启动训练或采样。')
        }}
      </span>
    </div>
    <template #footer>
      <button :disabled="busy" @click="$emit('close')">{{ closeLabel() }}</button>
      <button
        v-if="report && Object.keys(report.conversions).length"
        class="primary"
        @click="converting = true"
      >
        <FolderOutput :size="16" />
        {{ tx('转换并另存') }}
      </button>
    </template>
    <WeightConvert
      v-if="converting && report"
      :report="report"
      :request="request"
      @close="converting = false"
    />
  </Modal>
</template>
<style scoped>
.weight-inspector {
  width: min(910px, 96vw);
  color: var(--fg);
}
.weight-source {
  display: grid;
  grid-template-columns: minmax(0, 1.4fr) minmax(0, 1fr) auto;
  gap: 12px;
  align-items: end;
}
.weight-source button {
  min-height: 36px;
  white-space: nowrap;
}
.weight-source .input-group {
  display: grid;
  min-width: 0;
  grid-template-columns: minmax(0, 1fr);
  gap: 6px;
}
.weight-source select {
  max-width: 100%;
  width: 100%;
  min-height: 36px;
}
label {
  font-size: 13px;
  font-weight: 600;
}
.run-source {
  height: 36px;
  min-width: 0;
  display: flex;
  align-items: center;
  gap: 7px;
}
.run-source svg {
  color: var(--a);
  flex-shrink: 0;
}
.run-source strong {
  font-size: 14px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.weight-intro {
  min-height: 170px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 10px;
  color: var(--muted);
  text-align: center;
  font-size: 13px;
}
.weight-intro strong {
  color: var(--fg);
  font-size: 15px;
}
.error {
  color: var(--error);
  overflow-wrap: anywhere;
}
@media (max-width: 680px) {
  .weight-source {
    grid-template-columns: minmax(0, 1fr) auto;
  }
  .weight-source > :first-child {
    grid-column: 1/-1;
  }
}
</style>
