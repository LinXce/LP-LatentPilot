<script setup lang="ts">
import { computed, ref } from 'vue'
import { FileBox, FolderOpen, Layers, Plus, X } from '@lucide/vue'
import { resolved } from '../flow/resources'
import PathPicker from '../ui/PathPicker.vue'
import type { LocalDraft } from './samplingSession'
const props = defineProps<{ draft: LocalDraft; single: boolean }>()
const editing = ref<number>()
const error = ref('')
const files = computed(() =>
  props.single ? (props.draft.asset ? [props.draft.asset] : []) : props.draft.ids,
)
function remove(i: number) {
  const d = props.draft
  error.value = ''
  if (props.single) {
    d.ids = d.ids.filter((k) => k !== d.asset)
    d.asset = ''
  } else {
    const [removed] = d.ids.splice(i, 1)
    if (removed === d.asset) d.asset = d.ids[0] ?? ''
  }
}
function assign(value: unknown) {
  if (typeof value !== 'string' || !value || editing.value == null) return
  const d = props.draft
  const prior = files.value[editing.value]
  error.value = ''
  if (props.single) {
    const idx = d.ids.indexOf(d.asset)
    d.asset = value
    if (!d.ids.includes(value)) {
      if (idx >= 0) d.ids[idx] = value
      else d.ids.push(value)
    }
    return
  }
  if (value !== prior && d.ids.includes(value)) {
    error.value = '已选择这份权重'
    return
  }
  d.ids.splice(editing.value, 1, value)
  if (!d.asset || d.asset === prior) d.asset = value
}
</script>
<template>
  <section class="local-weights">
    <div class="heading">
      <h3>
        <Layers :size="16" />
        LoRA / LoKr
      </h3>
      <small v-if="single">{{ files.length ? '单份权重' : '可选 · 当前仅用底模' }}</small>
      <small v-else>已选 {{ files.length }} 份</small>
    </div>
    <div class="picked scroll" v-if="files.length">
      <div v-for="(file, i) in files" :key="file" class="local-file">
        <button
          class="filename"
          :title="resolved(file)"
          @click="editing = i"
          :aria-label="'更换权重 ' + (i + 1)"
        >
          <FileBox :size="15" />
          <span>{{ file.split('/').pop() }}</span>
        </button>
        <button :aria-label="'移除权重 ' + (i + 1)" title="移除此权重" @click="remove(i)">
          <X :size="15" />
        </button>
      </div>
    </div>
    <button
      class="choose-adapter"
      v-if="!single || !files.length"
      :disabled="files.length >= 64"
      @click="editing = files.length"
    >
      <component :is="files.length ? Plus : FolderOpen" :size="15" />
      {{ files.length ? '添加权重' : '选择本地权重' }}
      <span v-if="!files.length" aria-hidden="true">.safetensors</span>
    </button>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <label v-if="single && files.length" class="strength">
      权重强度
      <input type="number" min="-100" max="100" step="0.1" v-model.number="draft.strength" />
    </label>
    <div v-if="!single" class="compare-row">
      <label class="strength">
        权重强度
        <input type="text" v-model="draft.strengths" aria-label="权重强度" placeholder="0.6, 1" />
      </label>
      <label class="baseline">
        <input v-model="draft.baseline" type="checkbox" />
        包含底模对照
      </label>
    </div>
    <small v-if="!single">用逗号分隔多档强度，同一提示词使用相同种子。</small>
    <PathPicker
      v-if="editing != null"
      field="resume.weights"
      :value="files[editing]"
      direct
      include-models
      paste-path
      @change="assign"
      @close="editing = undefined"
    />
  </section>
</template>
<style scoped>
.heading,
h3,
.local-file,
.filename,
.strength,
.baseline,
.compare-row {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
}
h3 {
  margin: 0 auto 0 0;
  font-size: 14px;
}
h3 svg,
.local-file svg {
  color: var(--a);
}
small {
  font-size: 12px;
  color: var(--muted);
}
.heading {
  margin-bottom: 7px;
}
.local-file {
  border: 1px solid var(--line);
  background: var(--panel);
  border-radius: var(--radius);
}
.local-file + .local-file {
  border-top: none;
}
.local-file button {
  height: 33px;
  padding: 5px 9px;
}
.picked {
  max-height: 132px;
  overflow: auto;
}
.filename {
  flex: 1;
  justify-content: flex-start;
  font-size: 13px;
  color: var(--a);
}
.filename span {
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}
.choose-adapter {
  width: 100%;
  background: var(--panel);
  color: var(--a);
  font-size: 13px;
  gap: 8px;
  min-height: 35px;
  border: 1px dashed var(--border);
  justify-content: flex-start;
  padding-inline: 12px;
}
.choose-adapter span {
  margin-left: auto;
  font-size: 12px;
  color: var(--muted);
}
.choose-adapter:hover {
  border-color: var(--a);
  background: var(--tint-bg);
}
.picked + .choose-adapter {
  margin-top: 5px;
}
.strength,
.baseline {
  font-size: 13px;
  min-height: 33px;
}
.strength {
  flex: 1;
  color: var(--muted);
}
.strength input {
  flex: 1;
  width: 0;
  min-width: 75px;
}
.local-weights > .strength,
.compare-row {
  margin-top: 8px;
}
.compare-row {
  flex-wrap: wrap;
  gap: 4px 16px;
  margin-bottom: 6px;
}
.compare-row .strength {
  flex-basis: 164px;
}
.baseline {
  cursor: pointer;
}
.baseline input {
  accent-color: var(--a);
  margin: 0;
  width: 15px;
  height: 15px;
}
</style>
