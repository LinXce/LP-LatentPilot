<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref } from 'vue'
import { FolderOutput, CircleCheck } from '@lucide/vue'
import { api } from '../http'
import { bytes, errorMessage } from '../format'
import type { WeightReport } from './state'
import { formatName, weightStem } from './report'
import Modal from '../ui/Modal.vue'
import ParamSelect from '../ui/ParamSelect.vue'
import PathPicker from '../ui/PathPicker.vue'
const props = defineProps<{ report: WeightReport; request: Record<string, unknown> }>()
defineEmits<{ close: [] }>()
const formats = Object.keys(props.report.conversions)
const format = ref(formats.includes('comfy') ? 'comfy' : formats[0])
const stem = weightStem(props.report.filename).slice(0, 108)
const custom = ref<string>()
const name = computed({
  get: () => custom.value ?? stem + '-' + format.value,
  set: (v: string) => (custom.value = v),
})
const destination = ref('')
const error = ref(''),
  busy = ref(false)
const result = ref<{ path: string; sha256: string; bytes: number }>()
const ready = computed(() => !busy.value && !!destination.value && !!weightStem(name.value))
async function convert() {
  if (!ready.value || result.value) return
  busy.value = true
  error.value = ''
  try {
    result.value = await api('/weights/convert', {
      ...props.request,
      signature: props.report.signature,
      format: format.value,
      destination: destination.value,
      name: weightStem(name.value),
    })
  } catch (e) {
    error.value = errorMessage(e)
  } finally {
    busy.value = false
  }
}
</script>
<template>
  <Modal class="weight-convert" :title="tx('转换并另存权重')" :close-locked="busy" @close="$emit('close')">
    <div class="convert-fields">
      <strong>{{ report.filename }}</strong>
      <template v-if="result">
        <h4>
          <CircleCheck :size="16" />
          {{ tx('已另存并核验 · {0}', bytes(result.bytes)) }}
        </h4>
        <code>{{ result.path }}</code>
        <small>SHA-256 · {{ result.sha256 }}</small>
      </template>
      <template v-else>
        <label for="key-format">{{ tx('目标命名格式') }}</label>
        <ParamSelect
          id="key-format"
          :value="format"
          :disabled="busy"
          @change="format = ($event.target as HTMLSelectElement).value"
        >
          <option v-for="k in formats" :key="k" :value="k">{{ formatName[k] }}</option>
        </ParamSelect>
        <p>
          {{
            tx(
              '将改写 {0} 个张量名。矩阵、Alpha、精度和原文件都保持不变。训练层与配置仍需在使用时核对。',
              report.conversions[format],
            )
          }}
        </p>
        <label for="converted-dir">{{ tx('目标文件夹') }}</label>
        <PathPicker
          field="output.parent"
          control-id="converted-dir"
          :control-label="tx('转换目标目录')"
          :value="destination"
          :disabled="busy"
          @change="destination = String($event ?? '')"
        />
        <label for="converted-name">{{ tx('新文件名') }}</label>
        <div class="filename">
          <input
            id="converted-name"
            v-model="name"
            maxlength="120"
            :disabled="busy"
            @change="name = weightStem(name)"
          />
          <span v-if="!name.trimEnd().toLowerCase().endsWith('.safetensors')">.safetensors</span>
        </div>
        <p v-if="error" role="alert" class="error">{{ error }}</p>
      </template>
    </div>
    <template #footer>
      <button :disabled="busy" @click="$emit('close')">{{ result ? tx('完成') : tx('返回') }}</button>
      <button class="primary" v-if="!result" :disabled="!ready" @click="convert">
        <FolderOutput :size="15" />
        {{ busy ? tx('正在写入并核验') : tx('确认另存') }}
      </button>
    </template>
  </Modal>
</template>
<style scoped>
.weight-convert {
  width: min(540px, 95vw);
}
.convert-fields {
  display: flex;
  flex-direction: column;
  gap: 7px;
  overflow-wrap: anywhere;
}
.filename,
h4 {
  display: flex;
  align-items: center;
  gap: 7px;
}
input {
  flex: 1;
  min-width: 0;
}
label {
  margin-top: 8px;
}
p,
span,
small {
  color: var(--muted);
  font-size: 13px;
  line-height: 1.6;
  margin: 0;
}
.error {
  color: var(--error);
}
code {
  background: var(--raised);
  padding: 10px;
}
h4 {
  margin: 10px 0;
  color: var(--a);
}
</style>
