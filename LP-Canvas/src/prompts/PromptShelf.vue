<script setup lang="ts">
import { computed, ref, shallowRef, watch } from 'vue'
import {
  BookMarked,
  Plus,
  Search,
  Pencil,
  Trash2,
  RefreshCw,
  ChevronLeft,
  ChevronRight,
  ListPlus,
  Check,
} from '@lucide/vue'
import { api, notify, snapshot } from '../client'
import { canUsePresets } from '../flow/presetActions'
import { dateLabel } from '../library/state'
import Modal from '../ui/Modal.vue'
import ParamSelect from '../ui/ParamSelect.vue'
import { usePresetList } from '../ui/usePresetList'
import PromptTemplateForm from './PromptTemplateForm.vue'
import {
  fromPreset,
  promptProblem,
  type ApplyPrompts,
  type PromptEdit,
  type PromptSet,
  type Size,
} from './templates'

const props = defineProps<{
  inline?: boolean
  apply?: ApplyPrompts
  single?: boolean
  live?: boolean
  size?: Size
  negativeLocked?: boolean
  maxRows?: number
  existing?: number
}>()
const emit = defineEmits<{ close: [] }>()
const {
  search,
  sort,
  result,
  chosen,
  flow,
  error,
  loading,
  busy,
  confirming,
  page,
  choose,
  remove,
  binding,
  reveal,
} = usePresetList('prompts', canUsePresets)
const form = shallowRef<{ edit?: PromptEdit; initial?: PromptSet }>()
const preview = computed(() => flow.value && fromPreset(flow.value, props.size))
const selected = ref(new Set<number>())
const one = ref(0)
const useNegative = ref(false)
const detail = ref<HTMLElement>()
watch(preview, (data) => {
  selected.value = new Set(data?.rows.keys())
  one.value = 0
  useNegative.value = !props.negativeLocked && !!data?.negative?.trim()
  if (detail.value) detail.value.scrollTop = 0
})
const payload = computed(() => ({
  rows:
    preview.value?.rows
      .filter((_, i) => (props.single ? i === one.value : selected.value.has(i)))
      .map((row) => ({ ...row })) ?? [],
  negative: useNegative.value && !props.negativeLocked ? preview.value?.negative : undefined,
}))
const problem = computed(() => {
  if (!preview.value || !props.apply) return ''
  if (!payload.value.rows.length && !payload.value.negative) return '请勾选要使用的提示词'
  if (payload.value.rows.length > (props.maxRows ?? Infinity))
    return '最多选择 ' + props.maxRows + ' 条提示词'
  return promptProblem(payload.value, Object.values(snapshot.value.catalogs)[0]?.fields ?? {})
})
const full = computed(() => (props.existing ?? 0) + payload.value.rows.length > (props.maxRows ?? Infinity))
function edit() {
  if (!chosen.value || !flow.value) return
  form.value = {
    initial: preview.value,
    edit: { ...binding(chosen.value), name: chosen.value.name, flow: flow.value, size: props.size },
  }
}
function saved(id: string, name: string) {
  form.value = undefined
  reveal(id)
  notify('已保存提示词模板「' + name + '」')
}
function use(append: boolean) {
  const item = chosen.value
  if (!item || !flow.value || busy.value || confirming.value || problem.value || !props.apply) return
  if (append && (full.value || !payload.value.rows.length || props.single)) return
  const next = append ? { rows: payload.value.rows } : payload.value
  if (!props.apply(next, append)) {
    error.value = '当前参数已变化或无法写入，请关闭后重新打开。'
    return
  }
  void api('/library/visit', binding(item)).catch(() => notify('提示词已应用，最近使用时间未能更新'))
  emit('close')
}
</script>

<template>
  <Modal
    :inline="inline"
    :title="inline ? '提示词管理' : '提示词库'"
    class="prompt-shelf"
    :close-locked="busy"
    @close="emit('close')"
  >
    <div class="shelf-inner">
      <div class="flex-row tools">
        <label class="search-field">
          <Search :size="16" />
          <input
            v-model="search"
            type="search"
            maxlength="120"
            aria-label="搜索提示词模板"
            :placeholder="
              snapshot.capabilities.features.includes('prompt_search')
                ? '搜索名称、正向或负向提示词'
                : '搜索模板名称'
            "
            :disabled="!canUsePresets || busy"
          />
        </label>
        <ParamSelect
          :value="sort"
          :disabled="busy || !canUsePresets"
          aria-label="提示词排序"
          @change="sort = ($event.target as HTMLSelectElement).value"
        >
          <option value="accessed">最近使用</option>
          <option value="updated">最近保存</option>
          <option value="name">名称排序</option>
        </ParamSelect>
        <button
          class="refresh"
          title="刷新"
          aria-label="刷新提示词库"
          :disabled="busy || !canUsePresets"
          @click="page(result?.offset, chosen?.id)"
        >
          <RefreshCw :size="16" />
        </button>
        <button class="primary" :disabled="busy || !canUsePresets" @click="form = {}">
          <Plus :size="16" />
          新建模板
        </button>
      </div>
      <div v-if="error" role="alert" class="error">{{ error }}</div>
      <div v-if="!canUsePresets || loading || !result?.items.length" class="shelf-empty" role="status">
        <BookMarked :size="35" :stroke-width="1.5" />
        <template v-if="!canUsePresets">
          <strong>提示词库需要连接本机引擎</strong>
          离线时仍可直接填写工作流提示词。
        </template>
        <template v-else-if="loading">正在读取提示词…</template>
        <template v-else-if="error">请刷新后重试</template>
        <template v-else-if="search.trim()">
          <strong>没有匹配的提示词</strong>
          <button class="outline" @click="search = ''">清空搜索</button>
        </template>
        <template v-else>
          <strong>保存常用的采样提示词</strong>
          <span>在这里新建模板，或在「采样提示词」节点中点击「存为模板」。</span>
          <span>训练采样和单独生图都能使用，模板只保存在本机。</span>
        </template>
      </div>
      <div v-else class="shelf-grid">
        <section class="index">
          <header class="flex-row">
            <strong>我的模板</strong>
            <small>{{ result.total }}</small>
            <span class="grow" />
            <template v-if="result.total > result.limit">
              <button
                :disabled="!result.offset || busy"
                aria-label="上一页提示词"
                @click="page(result.offset - result.limit)"
              >
                <ChevronLeft :size="15" />
              </button>
              <small>
                {{ 1 + result.offset / result.limit }} / {{ Math.ceil(result.total / result.limit) }}
              </small>
              <button
                :disabled="result.offset + result.limit >= result.total || busy"
                aria-label="下一页提示词"
                @click="page(result.offset + result.limit)"
              >
                <ChevronRight :size="15" />
              </button>
            </template>
          </header>
          <div class="entries" :key="result.offset + search + sort">
            <button
              v-for="item in result.items"
              :key="item.id"
              :aria-pressed="chosen?.id === item.id"
              :disabled="busy"
              @click="choose(item)"
            >
              <BookMarked :size="16" />
              <span>
                <b>{{ item.name }}</b>
                <small v-if="sort === 'accessed' && item.accessed">
                  使用于 {{ dateLabel.format(item.accessed) }}
                </small>
                <small v-else>保存于 {{ dateLabel.format(item.updated) }}</small>
              </span>
            </button>
          </div>
        </section>
        <section v-if="chosen" class="preview">
          <header class="flex-row">
            <strong :title="chosen.name">{{ chosen.name }}</strong>
            <span class="grow" />
            <template v-if="confirming">
              <button class="outline" :disabled="busy" @click="confirming = false">保留</button>
              <button class="outline error" :disabled="busy" @click="remove">确认删除</button>
            </template>
            <template v-else>
              <button class="outline" :disabled="busy || !flow" @click="edit">
                <Pencil :size="14" />
                编辑
              </button>
              <button
                class="delete"
                title="删除模板"
                aria-label="删除提示词模板"
                :disabled="busy"
                @click="remove"
              >
                <Trash2 :size="15" />
              </button>
            </template>
          </header>
          <div ref="detail" class="detail">
            <template v-if="preview">
              <div v-if="preview.rows.length" class="flex-row detail-title">
                <strong>正向提示词 · {{ preview.rows.length }}</strong>
                <span class="grow" />
                <small v-if="single && preview.rows.length > 1">单图模式，选择一条</small>
                <button
                  v-else-if="apply && preview.rows.length > 1"
                  @click="
                    selected =
                      selected.size === preview.rows.length ? new Set() : new Set(preview.rows.keys())
                  "
                >
                  {{ selected.size === preview.rows.length ? '取消全选' : '全选' }}
                </button>
              </div>
              <label
                v-for="(row, i) in preview.rows"
                :key="i"
                class="prompt-card"
                :class="{ selectable: apply }"
              >
                <span class="flex-row">
                  <input
                    v-if="apply && single"
                    type="radio"
                    name="single-prompt"
                    v-model="one"
                    :value="i"
                    :aria-label="'选择第 ' + (i + 1) + ' 条'"
                  />
                  <input
                    v-else-if="apply"
                    type="checkbox"
                    v-model="selected"
                    :value="i"
                    :aria-label="'选择第 ' + (i + 1) + ' 条'"
                  />
                  <b>第 {{ i + 1 }} 条</b>
                  <span class="grow" />
                  <small>{{ row.width }} × {{ row.height }}</small>
                </span>
                <span class="text">{{ row.prompt }}</span>
              </label>
              <label
                v-if="preview.negative"
                class="prompt-card negative"
                :class="{ selectable: apply && !negativeLocked }"
              >
                <span class="flex-row">
                  <input
                    v-if="apply && !negativeLocked"
                    type="checkbox"
                    v-model="useNegative"
                    aria-label="替换负向提示词"
                  />
                  <b>共用负向提示词</b>
                  <small v-if="negativeLocked">
                    {{ live ? '沿用当前训练的负向设置' : '由连线提供，将保留原值' }}
                  </small>
                </span>
                <span class="text">{{ preview.negative }}</span>
              </label>
              <p v-else>未设置负向提示词，使用时保留原值。</p>
              <p v-if="inline">修改或删除模板，不会影响已使用它的工作流。</p>
            </template>
            <p v-else-if="!error">正在读取内容…</p>
          </div>
        </section>
      </div>
    </div>
    <template v-if="apply" #footer>
      <small v-if="problem" class="error" role="alert">{{ problem }}</small>
      <small v-else-if="live">
        只填入正向提示词，采样尺寸和负向设置沿用当前训练。返回后点击「立即采样」生成。
      </small>
      <small v-else-if="preview && !single && payload.rows.length">
        {{
          full
            ? '追加后超出 ' + maxRows + ' 条上限'
            : '已选 ' + payload.rows.length + ' 条，追加时保留原负向词'
        }}
      </small>
      <span class="grow" />
      <button
        v-if="!single"
        class="outline"
        :disabled="!flow || confirming || busy || !!problem || !payload.rows.length || full"
        @click="use(true)"
      >
        <ListPlus :size="16" />
        追加
      </button>
      <button class="primary" :disabled="!flow || confirming || busy || !!problem" @click="use(false)">
        <Check :size="16" />
        {{ live ? '填入临时提示词' : !payload.rows.length && payload.negative ? '仅替换负向词' : '替换' }}
      </button>
    </template>
  </Modal>
  <Teleport to="body">
    <PromptTemplateForm v-if="form" v-bind="form" @saved="saved" @close="form = undefined" />
  </Teleport>
</template>
<style scoped src="./shelf.css"></style>
