<script setup lang="ts">
import { computed } from 'vue'
import PathPicker from '../ui/PathPicker.vue'
import { modelKey } from '../flow/graph'
import { display, label } from '../flow/labels'
import { snapshot } from '../client'
import { modelPaths, type PresetKind } from './bindings'
import type { Params, Value } from '../flow/types'
const props = defineProps<{ kind: PresetKind; params: Params }>()
const emit = defineEmits<{ change: [value: Params] }>()
const fields = computed(() => Object.values(snapshot.value.catalogs)[0].fields)
const mode = computed(
  () => props.params['data.caption_format'] ?? fields.value['data.caption_format'].default,
)
function set(key: string, value?: Value) {
  const params = { ...props.params }
  if (value === undefined || value === '') delete params[key]
  else params[key] = value
  emit('change', params)
}
const boolKeys = ['data.recursive', 'data.flip', 'data.alpha_mask', 'data.validation_only']
</script>
<template>
  <template v-if="kind === 'model'">
    <label class="entry-field">
      底模类型
      <select :value="params[modelKey]" @change="set(modelKey, ($event.target as HTMLSelectElement).value)">
        <option v-for="m in snapshot.capabilities.components.base_models" :key="m.id" :value="m.id">
          {{ m.label }}
        </option>
      </select>
    </label>
    <p>绑定管线目录，或分别指定模型文件。未填的分件由引擎在本机查找。保存路径不会下载权重。</p>
    <div v-for="key in modelPaths" :key="key" class="entry-field">
      <span>{{ label(key) }}</span>
      <PathPicker :field="key" :value="params[key]" paste-path @change="set(key, $event)" />
    </div>
  </template>
  <template v-else>
    <div class="entry-field">
      数据目录
      <PathPicker
        field="data.directory"
        :value="params['data.directory']"
        paste-path
        @change="set('data.directory', $event)"
      />
    </div>
    <div class="entry-grid">
      <label
        class="entry-field"
        v-for="key in mode === 'fixed'
          ? ['data.caption_format']
          : ['data.caption_format', 'data.caption_extension']"
        :key="key"
      >
        {{ label(key) }}
        <select
          :value="params[key] ?? fields[key].default"
          @change="set(key, ($event.target as HTMLSelectElement).value)"
        >
          <option v-for="choice in fields[key].choices" :key="String(choice)" :value="choice">
            {{ display(choice) }}
          </option>
        </select>
      </label>
    </div>
    <label v-if="mode === 'fixed'" class="entry-field">
      固定提示词
      <textarea
        rows="3"
        :value="String(params['data.fixed_caption'] ?? '')"
        @input="set('data.fixed_caption', ($event.target as HTMLTextAreaElement).value)"
      />
    </label>
    <div v-if="mode !== 'layout_json'" class="entry-grid">
      <label class="entry-field" v-for="key in ['data.prefix', 'data.suffix']" :key="key">
        {{ label(key) }}
        <input :value="params[key]" @input="set(key, ($event.target as HTMLInputElement).value)" />
      </label>
    </div>
    <p v-else>布局字幕含空间信息，保存时会移除前后缀并关闭翻转。</p>
    <div class="entry-grid">
      <label class="entry-field" v-for="key in ['data.repeats', 'data.weight']" :key="key">
        {{ label(key) }}
        <input
          type="number"
          :min="fields[key].minimum ?? undefined"
          :max="fields[key].maximum ?? undefined"
          :step="fields[key].type === 'int' ? 1 : 'any'"
          :value="params[key] ?? fields[key].default"
          @input="set(key, ($event.target as HTMLInputElement).valueAsNumber)"
        />
      </label>
    </div>
    <div class="entry-grid switches">
      <label v-for="key in boolKeys" :key="key">
        <input
          type="checkbox"
          :disabled="key === 'data.flip' && mode === 'layout_json'"
          :checked="key === 'data.flip' && mode === 'layout_json' ? false : Boolean(params[key])"
          @change="set(key, ($event.target as HTMLInputElement).checked)"
        />
        {{ label(key) }}
      </label>
    </div>
    <p>每个条目对应一个子集。分辨率、分桶和整组验证策略由画布的「数据集」负责。</p>
  </template>
</template>
