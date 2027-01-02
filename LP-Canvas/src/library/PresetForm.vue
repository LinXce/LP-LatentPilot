<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { ChevronDown } from '@lucide/vue'
import ParamSelect from '../ui/ParamSelect.vue'
import AdjustDataset from './AdjustDataset.vue'
import PathPicker from '../ui/PathPicker.vue'
import { display, label } from '../flow/labels'
import { captionHint } from '../flow/captions'
import { detachImages } from '../flow/datasetEdits'
import { snapshot } from '../client'
import { legacyOptions } from './subsets'
import { modelPaths, type PresetKind } from './bindings'
import type { Params, Value } from '../flow/types'
const props = defineProps<{ kind: PresetKind; params: Params }>()
const emit = defineEmits<{ change: [value: Params] }>()
const fields = computed(() => Object.values(snapshot.value.catalogs)[0].fields)
const value = (key: string) => props.params[key] ?? fields.value[key].default
const mode = computed(() => String(value('data.caption_format')))
const extension = computed(() =>
  mode.value === 'auto'
    ? tx('自动识别')
    : mode.value === 'variants'
      ? '.json'
      : String(value('data.caption_extension')),
)
function set(key: string, value?: Value) {
  const params = { ...props.params }
  if (key === 'data.directory' && params[key] && value !== params[key]) detachImages(params)
  if (value === undefined || value === '') delete params[key]
  else params[key] = value
  emit('change', params)
}
const parts = modelPaths.filter((key) => key !== 'model.root')
const partCount = computed(() =>
  parts.reduce((count, key) => {
    const p = props.params[key]
    return count + (Array.isArray(p) ? p.length : Number(!!p))
  }, 0),
)
const layout = computed(() => mode.value === 'layout_json')
const affixes = ['data.prefix', 'data.suffix']
const fileSummary = computed(() => {
  const items = mode.value === 'fixed' ? [] : [extension.value]
  if (!layout.value) {
    if (value('data.prefix')) items.push(tx('已加前缀'))
    if (value('data.suffix')) items.push(tx('已加后缀'))
  }
  return items.join(' · ') || tx('未设置')
})
const example = computed(() => {
  const content =
    mode.value === 'fixed'
      ? String(value('data.fixed_caption')).trim()
      : mode.value === 'tags'
        ? 'sky, clouds'
        : tx('云朵飘过天空')
  return (String(value('data.prefix')) + content + String(value('data.suffix'))).trim()
})
const legacy = computed(() => legacyOptions(props.params))
</script>
<template>
  <template v-if="kind === 'model'">
    <div class="entry-field model-bindings">
      {{ label('model.root') }}
      <PathPicker
        field="model.root"
        :value="params['model.root']"
        paste-path
        @change="set('model.root', $event)"
      />
    </div>
    <p class="preset-note">{{ tx('选择管线目录，或展开下方设置单独指定分件。保存时不会下载模型。') }}</p>
    <details class="preset-options">
      <summary>
        <ChevronDown :size="15" />
        {{ tx('分件与搜索目录') }}
        <small>{{ partCount ? tx('已指定 {0} 个路径', partCount) : tx('选填') }}</small>
      </summary>
      <div class="entry-grid model-parts">
        <div v-for="key in parts" :key="key" class="entry-field">
          <span>{{ label(key) }}</span>
          <PathPicker :field="key" :value="params[key]" paste-path @change="set(key, $event)" />
        </div>
      </div>
    </details>
  </template>
  <template v-else>
    <div class="entry-field">
      <div class="directory-heading">
        <span>
          {{ tx('数据目录') }}
          <small class="required-note">{{ tx('必填') }}</small>
        </span>
        <label>
          <input
            type="checkbox"
            :checked="Boolean(value('data.recursive'))"
            @change="set('data.recursive', ($event.target as HTMLInputElement).checked)"
          />
          {{ label('data.recursive') }}
        </label>
      </div>
      <PathPicker
        field="data.directory"
        :control-label="tx('数据目录')"
        :value="params['data.directory']"
        paste-path
        @change="set('data.directory', $event)"
      />
    </div>
    <div class="entry-field">
      <span>{{ label('data.caption_format') }}</span>
      <ParamSelect
        :aria-label="tx('文本标签格式')"
        :value="mode"
        @change="set('data.caption_format', ($event.target as HTMLSelectElement).value)"
      >
        <option
          v-for="choice in fields['data.caption_format'].choices"
          :key="String(choice)"
          :value="choice"
        >
          {{ display(choice, 'data.caption_format') }}
        </option>
      </ParamSelect>
    </div>
    <p class="preset-note">{{ captionHint(mode, extension) }}</p>
    <div v-if="mode === 'fixed'" class="entry-field">
      <span>
        {{ tx('固定提示词') }}
        <small class="required-note">{{ tx('必填') }}</small>
      </span>
      <textarea
        :aria-label="tx('固定提示词')"
        required
        rows="2"
        :placeholder="tx('输入所有图片共用的提示词')"
        :value="String(value('data.fixed_caption'))"
        @input="set('data.fixed_caption', ($event.target as HTMLTextAreaElement).value)"
      />
    </div>
    <details class="preset-options">
      <summary>
        <ChevronDown :size="15" />
        {{ layout ? tx('标签文件') : mode === 'fixed' ? tx('前后缀') : tx('标签文件与前后缀') }}
        <small>{{ fileSummary }}</small>
      </summary>
      <div class="preset-body">
        <div v-if="mode !== 'fixed' && mode !== 'variants' && mode !== 'auto'" class="entry-field">
          <span>{{ label('data.caption_extension') }}</span>
          <ParamSelect
            :aria-label="tx('标签文件扩展名')"
            :value="extension"
            @change="set('data.caption_extension', ($event.target as HTMLSelectElement).value)"
          >
            <option
              v-for="choice in fields['data.caption_extension'].choices"
              :key="String(choice)"
              :value="choice"
            >
              {{ display(choice) }}
            </option>
          </ParamSelect>
        </div>
        <template v-if="!layout">
          <div class="entry-grid">
            <div class="entry-field" v-for="key in affixes" :key="key">
              <span>{{ label(key) }}</span>
              <input
                :aria-label="label(key)"
                :value="params[key]"
                :placeholder="key === 'data.prefix' ? tx('例如 style, ') : tx('例如 , daylight')"
                @input="set(key, ($event.target as HTMLInputElement).value)"
              />
            </div>
          </div>
          <p class="preset-note">{{ tx('前后缀可以同时使用，逗号和空格需自行填写。') }}</p>
          <p v-if="example && (value('data.prefix') || value('data.suffix'))" class="caption-example">
            {{ mode === 'fixed' ? tx('拼接结果') : tx('拼接示例') }}　
            <span>{{ example }}</span>
          </p>
        </template>
      </div>
    </details>
    <details class="preset-options" v-if="fields['data.mask_directory']">
      <summary>
        <ChevronDown :size="15" />
        {{ tx('独立蒙版') }}
        <small>{{ value('data.mask_directory') ? tx('已绑定') : tx('选填') }}</small>
      </summary>
      <div class="preset-body">
        <PathPicker
          field="data.mask_directory"
          :control-label="tx('独立蒙版目录')"
          :value="params['data.mask_directory']"
          paste-path
          @change="set('data.mask_directory', $event)"
        />
        <p class="preset-note">
          {{
            tx(
              '同名同尺寸灰度 PNG，子目录结构与原图一致。白色保留，黑色忽略，反转和背景权重可在节点里调节。',
            )
          }}
        </p>
      </div>
    </details>
    <AdjustDataset :params="params" @change="set('data.edits', $event.length ? $event : undefined)" />
    <p v-if="legacy.length" class="dataset-note">
      {{ tx('旧预设保留了「{0}」，可在工作流中调整。', legacy.map(label).join('」「')) }}
      <template v-if="layout && params['data.flip']">
        {{ tx('保存布局 JSON 时会移除不兼容的水平翻转。') }}
      </template>
    </p>
    <p v-else class="dataset-note">
      {{ tx('在「数据集」节点设置训练和验证选项，这些设置随工作流保存。') }}
    </p>
  </template>
</template>
