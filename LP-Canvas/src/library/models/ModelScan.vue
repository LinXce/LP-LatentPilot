<script setup lang="ts">
import { engineMessage } from '../../i18n/engine.ts'
import { tx } from '../../i18n/core.ts'
import { computed, nextTick, ref, shallowRef, watch } from 'vue'
import {
  FolderPlus,
  FolderSearch,
  Check,
  HardDrive,
  ChevronDown,
  ArrowRight,
  FolderInput,
  Download,
} from '@lucide/vue'
import { snapshot, roots, updateRoots } from '../../client'
import { resolved } from '../../flow/resources'
import PathPicker from '../../ui/PathPicker.vue'
import {
  partNames,
  request,
  useOperation,
  type Selection,
  type ScannedModel,
  type SavedModel,
  type ScanLayout,
} from './access'

const props = defineProps<{ comfy: boolean }>()
const emit = defineEmits<{
  busy: [value: boolean]
  done: [message: string, key: string]
  edit: [row: ScannedModel]
  download: [row: ScannedModel]
}>()
const { busy, error, run } = useOperation((value) => emit('busy', value))
const refs = ref<string[]>([])
const external = ref<string[]>([])
const result = shallowRef<ScannedModel[]>()
const results = ref<HTMLElement>()
const layout = shallowRef<ScanLayout>()
const warnings = ref<string[]>([])
const selected = ref<string[]>([])
const choices = computed(() => roots.value.filter((r) => r.role === 'models' && r.available))
const matches = computed(
  () => result.value?.filter((r) => r.proof && selected.value.includes(r.proof)) ?? [],
)
const extra = computed(() => layout.value?.external ?? [])
const ready = computed(() => result.value?.filter((r) => r.proof) ?? [])
const shownWarnings = computed(() => [...new Set([...warnings.value, ...(layout.value?.warnings ?? [])])])
let generation = 0
function clear() {
  result.value = undefined
  selected.value = []
  error.value = ''
}
watch(
  refs,
  async (value) => {
    const id = ++generation
    clear()
    layout.value = undefined
    external.value = []
    warnings.value = []
    if (!props.comfy || !value.length) return
    try {
      const list = await request<ScanLayout>('layout', { refs: value })
      if (id === generation) {
        layout.value = list
        external.value = list.external.filter((p) => p.ref && !p.unavailable).map((p) => p.path)
      }
    } catch (e) {
      if (id === generation) error.value = (e as Error).message
    }
  },
  { flush: 'sync' },
)
watch(external, clear, { flush: 'sync' })
function pick() {
  void run(tx('正在选择目录'), async () => {
    const added = await request<Selection>('pick', {})
    if (added.refs.length) {
      await updateRoots()
      refs.value = [...new Set([...refs.value, ...added.refs])]
    }
    warnings.value = added.warnings
  })
}
function setRefs(v: unknown) {
  refs.value = Array.isArray(v) ? v : []
}
function scan() {
  void run(tx('正在核对本地分件和权重头'), async () => {
    clear()
    const chosen = extra.value.filter((x) => !x.unavailable && external.value.includes(x.path))
    const extraRefs = chosen.filter((x) => x.ref).map((x) => x.ref)
    const paths = chosen.filter((x) => !x.ref).map((x) => x.path)
    if (paths.length) {
      const authorized = await request<Selection>('authorize', { refs: refs.value, paths })
      warnings.value = authorized.warnings
      if (!authorized.refs.length && !authorized.warnings.length) return
      await updateRoots()
      extraRefs.push(...authorized.refs)
      if (layout.value) layout.value = await request<ScanLayout>('layout', { refs: refs.value })
    }
    const data = await request<{ models: ScannedModel[]; warnings: string[] }>('scan', {
      refs: [...new Set([...refs.value, ...extraRefs])],
    })
    result.value = data.models
    warnings.value = [...warnings.value, ...data.warnings]
    if (ready.value.length === 1 && !ready.value[0].shared) selected.value = [ready.value[0].proof!]
    await nextTick()
    if (results.value) {
      results.value.scrollTop = 0
      if (matchMedia('(max-width: 720px)').matches) results.value.scrollIntoView({ block: 'start' })
    }
  })
}
function save() {
  void run(tx('正在复核并添加到底模库'), async () => {
    const items = matches.value.map(({ params, proof }) => ({ params, proof }))
    const data = await request<{ items: SavedModel[] }>('import', { items })
    const created = data.items.filter((r) => r.created).length
    emit(
      'done',
      tx(
        '已添加 {0} 个模型{1}',
        created,
        created < data.items.length ? tx('，已复用 {0} 个已有模型', data.items.length - created) : '',
      ),
      data.items[0].id,
    )
  })
}
function dit(row: ScannedModel) {
  const file = row.parts
    .find((p) => p.kind === 'transformer')
    ?.files.find((p) => p.endsWith('.safetensors'))
  return file?.split(/[/\\]/).at(-1)
}
</script>
<template>
  <div class="model-work">
    <div class="model-split">
      <section class="model-settings">
        <h3>{{ comfy ? tx('ComfyUI 所在目录') : tx('扫描范围') }}</h3>
        <p>
          {{
            comfy
              ? tx('可选整合包最外层或 ComfyUI 根目录。只选 models 可能找不到分词器。')
              : tx('可以同时选择多个文件夹，主模型、文本编码器和 VAE 可以分开放。')
          }}
        </p>
        <fieldset :disabled="!!busy">
          <button v-if="snapshot.capabilities.picker" class="outline model-wide" @click="pick">
            <FolderPlus :size="16" />
            {{ comfy ? tx('选择 ComfyUI 目录') : tx('选择多个目录') }}
          </button>
          <div v-if="choices.length" class="model-roots">
            <h4>{{ tx('已授权目录') }}</h4>
            <label v-for="r in choices" :key="r.ref">
              <input v-model="refs" type="checkbox" :value="r.ref" />
              <span>{{ r.path }}</span>
            </label>
          </div>
          <details class="model-advanced">
            <summary>
              <ChevronDown :size="15" />
              {{ tx('选择子目录或输入已授权路径') }}
            </summary>
            <PathPicker field="model.search_dirs" :value="refs" @change="setRefs" />
          </details>
          <template v-if="layout">
            <div v-for="dir in layout.detected" :key="dir" class="model-local">
              <HardDrive :size="15" />
              {{ dir }}
            </div>
            <template v-if="extra.length">
              <h4>{{ tx('外部模型路径 · {0}', extra.length) }}</h4>
              <p>{{ tx('来自 extra_model_paths.yaml。勾选后，首次读取外部目录需要你确认。') }}</p>
              <div class="model-roots">
                <label v-for="item in extra" :key="item.path">
                  <input
                    v-model="external"
                    type="checkbox"
                    :value="item.path"
                    :disabled="item.unavailable || (!item.ref && !snapshot.capabilities.picker)"
                  />
                  <span>
                    {{ item.path }}
                    <small>
                      {{ item.kind }} ·
                      {{
                        item.unavailable
                          ? tx('路径失效')
                          : item.ref
                            ? tx('已授权')
                            : snapshot.capabilities.picker
                              ? tx('待授权')
                              : tx('请先授权目录')
                      }}
                    </small>
                  </span>
                </label>
              </div>
            </template>
            <p v-else>{{ tx('没有找到额外的模型路径配置。') }}</p>
          </template>
          <button class="primary model-wide" :disabled="!refs.length || (comfy && !layout)" @click="scan">
            <FolderSearch :size="16" />
            {{ tx('扫描本地文件') }}
          </button>
        </fieldset>
        <p v-for="w in shownWarnings" :key="w" class="model-warning">{{ engineMessage(w) }}</p>
      </section>
      <section ref="results" class="model-results">
        <h3>
          {{ tx('扫描结果') }}
          <small v-if="result">{{ tx('{0} 组可导入', ready.length) }}</small>
        </h3>
        <div class="model-empty" v-if="!result">
          <FolderSearch :size="33" />
          <strong>{{ busy || tx('选择目录后扫描底模') }}</strong>
          <p>{{ tx('仅检查本机文件，导入时保存路径。不会复制权重或自动下载。') }}</p>
        </div>
        <article
          v-for="(item, i) in result"
          :key="i"
          class="model-match"
          :class="{ chosen: item.proof && selected.includes(item.proof) }"
        >
          <div class="model-row">
            <label>
              <input
                v-model="selected"
                type="checkbox"
                :disabled="!!busy || !item.proof"
                :value="item.proof"
              />
              <span>
                <strong>{{ item.name }}</strong>
                <small v-if="dit(item)">{{ dit(item) }}</small>
              </span>
            </label>
            <span v-if="item.proof" class="model-ready">
              <Check :size="14" />
              {{ tx('分件完整') }}
            </span>
            <span v-else class="model-warn-text">{{ item.error ? tx('需检查') : tx('缺少分件') }}</span>
          </div>
          <div class="model-specs">
            <span v-for="part in item.parts.filter((p) => p.precision)" :key="part.kind">
              {{ partNames[part.kind] }}
              <b>{{ part.precision }}</b>
            </span>
          </div>
          <p v-if="item.shared" class="model-warning">
            {{ tx('多个版本命中了同一份权重，请按实际版本勾选。') }}
          </p>
          <p v-if="item.error" class="model-warning">{{ engineMessage(item.error) }}</p>
          <p v-else-if="item.missing.length" class="model-warn-text">
            {{ tx('缺少{0}', item.missing.map((p) => partNames[p]).join(tx('、'))) }}
          </p>
          <p v-if="item.incompatible?.length">
            {{
              tx('已排除与此底模不匹配的{0}。', item.incompatible.map((p) => partNames[p]).join(tx('、')))
            }}
          </p>
          <details v-if="item.parts.length" class="model-advanced">
            <summary>
              <ChevronDown :size="15" />
              {{ tx('查看分件路径') }}
            </summary>
            <template v-for="p in item.parts" :key="p.kind">
              <b>{{ partNames[p.kind] }}</b>
              <span v-for="file in p.files" :key="file" class="model-path">{{ file }}</span>
            </template>
          </details>
          <p v-else class="model-path">{{ resolved(String(item.params['model.root'])) }}</p>
          <div v-if="!item.proof" class="model-row model-actions">
            <button class="outline" :disabled="!!busy" @click="emit('edit', item)">
              {{ tx('手动补充') }}
              <ArrowRight :size="14" />
            </button>
            <button
              v-if="item.missing.length && !item.error"
              :disabled="!!busy"
              @click="emit('download', item)"
            >
              <Download :size="15" />
              {{ tx('下载缺失分件') }}
            </button>
          </div>
        </article>
      </section>
    </div>
    <footer class="model-bottom">
      <p v-if="error" role="alert">{{ error }}</p>
      <p v-else role="status">{{ busy || tx('已选 {0} 组模型', selected.length) }}</p>
      <button v-if="result" class="primary" @click="save" :disabled="!!busy || !matches.length">
        <FolderInput :size="16" />
        {{ tx('添加所选底模') }}
      </button>
    </footer>
  </div>
</template>
