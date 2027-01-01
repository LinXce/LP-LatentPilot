<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { ref, computed } from 'vue'
import { FolderOutput } from '@lucide/vue'
import { api } from '../http'
import { bytes, errorMessage } from '../format'
import { resolved } from '../flow/resources'
import PathPicker from '../ui/PathPicker.vue'
import Modal from '../ui/Modal.vue'
import type { Artifact } from './protocol'
import { fileLabel } from './trialPlan'
const props = defineProps<{ run: string; file: Artifact }>()
defineEmits<{ close: [] }>()
const name = ref((props.file.path.split('/').at(-1) ?? '').replace(/\.safetensors$/i, '').slice(0, 120))
const directory = ref(''),
  error = ref(''),
  copied = ref(''),
  busy = ref(false)
const ready = computed(() => !!directory.value && !!name.value.trim() && !busy.value)
function chooseDirectory(value: unknown) {
  directory.value = String(value ?? '')
  error.value = ''
}
async function transfer() {
  if (!ready.value || copied.value) return
  busy.value = true
  error.value = ''
  try {
    const result = await api<{ path: string; sha256: string }>('/runs/' + props.run + '/copy-weight', {
      destination: directory.value,
      name: name.value.trim(),
      asset: props.file.id,
      sha256: props.file.sha256,
    })
    if (result.sha256 !== props.file.sha256) throw Error(tx('摘要不匹配，请检查目标文件。'))
    copied.value = result.path
  } catch (e) {
    error.value = errorMessage(e)
  } finally {
    busy.value = false
  }
}
</script>
<template>
  <Modal class="copy-weight" :title="tx('复制权重到本机目录')" :close-locked="busy" @close="$emit('close')">
    <strong>{{ fileLabel(file) }} · {{ bytes(file.bytes) }}</strong>
    <template v-if="!copied">
      <p>
        {{
          tx('可选择 ComfyUI 的 models/loras 文件夹。只复制所选权重，强度在加载时设置。已有文件会保留。')
        }}
      </p>
      <label>{{ tx('目标目录') }}</label>
      <PathPicker
        field="output.parent"
        :value="directory"
        :control-label="tx('权重目标目录')"
        :disabled="busy"
        @change="chooseDirectory"
      />
      <label for="copy-name">{{ tx('文件名') }}</label>
      <div class="new-name">
        <input v-model="name" maxlength="120" id="copy-name" :disabled="busy" />
        <span>.safetensors</span>
      </div>
      <code v-if="directory">{{ resolved(directory) }}/{{ name.trim() }}.safetensors</code>
    </template>
    <template v-else>
      <p role="status">{{ tx('复制完成，文件摘要一致。') }}</p>
      <code>{{ copied }}</code>
    </template>
    <p class="error" v-if="error" role="alert">{{ error }}</p>
    <template #footer>
      <button @click="$emit('close')" :disabled="busy">{{ copied ? tx('完成') : tx('返回') }}</button>
      <button v-if="!copied" class="primary" @click="transfer" :disabled="!ready">
        <FolderOutput :size="15" />
        {{ busy ? tx('正在核验并复制') : tx('确认复制') }}
      </button>
    </template>
  </Modal>
</template>
<style scoped>
.copy-weight {
  width: min(510px, 94vw);
  line-height: 1.65;
  color: var(--fg);
}
label,
code {
  display: block;
  margin: 14px 0 5px;
}
code {
  padding: 9px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  overflow-wrap: anywhere;
  font-size: 12px;
}
.new-name {
  display: flex;
  align-items: center;
  gap: 6px;
}
input {
  min-width: 0;
  flex: 1;
}
span {
  color: var(--muted);
}
</style>
