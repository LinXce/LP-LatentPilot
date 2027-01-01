<script setup lang="ts">
import { engineMessage } from '../../i18n/engine.ts'
import { tx } from '../../i18n/core.ts'
import { computed, ref, onMounted, shallowRef } from 'vue'
import { ArrowRight, FolderSync, RefreshCw, CheckCircle2 } from '@lucide/vue'
import PathPicker from '../../ui/PathPicker.vue'
import { resolved } from '../../flow/resources'
import { updateRoots } from '../../client'
import { request, useOperation, type Gap, type Repair } from './access'

const emit = defineEmits<{ busy: [value: boolean]; done: [message: string] }>()
const { busy, error, run } = useOperation((value) => emit('busy', value))
const items = shallowRef<Gap[]>()
const parent = ref('')
const moves = ref<Record<string, string>>({})
const count = computed(() => Object.keys(moves.value).length)
const preview = shallowRef<Repair>()
const shown = computed(() => preview.value?.items ?? items.value)
function choose(source: string, value: unknown) {
  if (typeof value === 'string' && value) moves.value[source] = value
  else delete moves.value[source]
  preview.value = undefined
  error.value = ''
}
function check(suggest = false) {
  void run(tx('正在检查模型库和已保存工作流'), async () => {
    await updateRoots()
    const data = await request<{ items: Gap[] }>('missing', suggest ? { parent: parent.value } : {})
    items.value = data.items
    moves.value = {}
    for (const item of data.items) if (item.suggested) moves.value[item.source] = item.suggested
    if (suggest && !count.value) error.value = tx('没有唯一匹配的路径，请逐项选择新位置。')
  })
}
function review() {
  void run(tx('正在验证新位置'), async () => {
    preview.value = await request<Repair>('preview-repair', { moves: moves.value })
  })
}
function revise() {
  preview.value = undefined
  error.value = ''
}
function apply() {
  void run(tx('正在重新关联路径'), async () => {
    const result = await request<{ count: number }>('repair', {
      moves: moves.value,
      proof: preview.value?.proof,
    })
    await updateRoots()
    emit('done', tx('已修复 {0} 条模型路径，请重新预检相关工作流。', result.count))
  })
}
onMounted(() => check())
</script>
<template>
  <div class="model-work">
    <div class="model-split">
      <section class="model-settings">
        <h3>{{ preview ? tx('确认路径变更') : tx('批量匹配新位置') }}</h3>
        <p>
          {{ tx('仅更新本机路径映射，使用这些引用的工作流会一起生效。训练记录和工作流文件保持原样。') }}
        </p>
        <fieldset v-if="!preview && items?.length" :disabled="!!busy">
          <h4>{{ tx('新位置的上级目录') }}</h4>
          <PathPicker
            field="model.root"
            :control-label="tx('新位置的上级目录')"
            :value="parent"
            @change="parent = String($event ?? '')"
          />
          <p>{{ tx('保留原文件夹名称时，可以按原来的目录结构一次匹配多条路径。') }}</p>
          <button class="outline model-wide" :disabled="!parent" @click="check(true)">
            <FolderSync :size="16" />
            {{ tx('匹配失效路径') }}
          </button>
        </fieldset>
        <p v-for="w in preview?.warnings" :key="w" class="model-warning">{{ engineMessage(w) }}</p>
      </section>
      <section class="model-results">
        <div class="model-row">
          <h3>
            {{ preview ? tx('将更新') : tx('失效路径') }}
            <small>{{ tx('{0} 条', shown?.length ?? '…') }}</small>
          </h3>
          <button v-if="!preview" :disabled="!!busy" @click="check()">
            <RefreshCw :size="15" />
            {{ tx('重新检查') }}
          </button>
        </div>
        <div v-if="shown && !shown.length" class="model-empty">
          <CheckCircle2 class="model-ready" :size="34" />
          <strong>{{ tx('未发现失效的模型路径') }}</strong>
          <p>{{ tx('此处检查已登记的路径。模型目录内的分件是否齐全，请使用「检查本地分件」。') }}</p>
        </div>
        <article
          class="model-match"
          v-for="(item, i) in shown"
          :key="item.source"
          :class="{ chosen: !!moves[item.source] }"
        >
          <strong class="model-path">{{ item.old }}</strong>
          <div v-if="preview" class="model-local">
            <ArrowRight :size="16" />
            {{ item.new }}
          </div>
          <template v-else>
            <PathPicker
              :field="item.file ? 'model.transformer' : 'model.root'"
              :control-id="'repair-' + i"
              :control-label="tx('替换路径 {0}', i + 1)"
              :disabled="!!busy"
              :value="moves[item.source]"
              @change="choose(item.source, $event)"
            />
            <p v-if="moves[item.source]" class="model-path">{{ resolved(moves[item.source]) }}</p>
          </template>
          <p v-if="item.models.length">{{ tx('关联模型　{0}', item.models.join(tx('、'))) }}</p>
          <p v-if="item.workflows.length">{{ tx('影响工作流　{0}', item.workflows.join(tx('、'))) }}</p>
          <p v-if="item.presets.length">{{ tx('影响预设　{0}', item.presets.join(tx('、'))) }}</p>
          <p v-if="!item.models.length && !item.workflows.length && !item.presets.length">
            {{ tx('没有已保存的引用') }}
          </p>
        </article>
      </section>
    </div>
    <footer class="model-bottom">
      <p v-if="error" role="alert">{{ error }}</p>
      <p v-else role="status">{{ busy || tx('已匹配 {0} 条路径', count) }}</p>
      <button v-if="preview" class="outline" :disabled="!!busy" @click="revise">
        {{ tx('返回修改') }}
      </button>
      <button
        v-if="items?.length"
        class="primary"
        :disabled="!!busy || !count"
        @click="preview ? apply() : review()"
      >
        {{ preview ? tx('确认修复') : tx('预览修复') }}
      </button>
    </footer>
  </div>
</template>
