<script setup lang="ts">
import { computed, ref, nextTick } from 'vue'
import { ChevronUp, ChevronDown, Plus, Copy, Trash2, Star, Folder, Box } from '@lucide/vue'
import { modelKey } from '../flow/graph'
import { resolved } from '../flow/resources'
import { snapshot } from '../client'
import {
  changeOrder,
  representative,
  modifyEntry,
  cleaned,
  type Collection,
  type Operation,
  type Entry,
} from './collections'
import type { PresetKind } from './bindings'
import { useChoiceFilter, useChoiceList } from './choiceList'
import GroupFilter from './GroupFilter.vue'
import Inventory from './Inventory.vue'
import PresetForm from './PresetForm.vue'
import Modal from '../ui/Modal.vue'

const props = defineProps<{ kind: PresetKind; multiple: boolean; active?: number }>()
const group = defineModel<Collection>({ required: true })
const index = ref(props.active ?? group.value.primary)
const removing = ref(false)
const model = props.kind === 'model'
const title = model ? '路径组' : '数据集'
const row = computed(() => group.value.entries[index.value])
const data = computed(() => cleaned(props.kind, row.value.params))
const list = ref<HTMLElement>()
const { query, choices } = useChoiceFilter(() => group.value.entries)
useChoiceList(list, index, () => choices.value)
const nickname = ref<HTMLInputElement>()
function change(patch: Partial<Entry>) {
  group.value = modifyEntry(props.kind, group.value, index.value, patch)
}
function select(indexNext: number) {
  index.value = indexNext
}
function alter(operation: Operation) {
  const result = changeOrder(props.kind, group.value, index.value, operation)
  removing.value = false
  query.value = ''
  group.value = result.group
  select(result.current)
  if (operation === 'add' || operation === 'copy') void nextTick(() => nickname.value?.select())
}
function hint(entry: Entry) {
  const path = representative(entry.params)
  return path ? resolved(path) : '等待绑定'
}
</script>
<template>
  <div class="group-editor" :class="{ single: !multiple }">
    <aside v-if="multiple" class="group-index">
      <div class="group-index-head">
        <strong>
          {{ model ? '模型路径组' : '数据集列表' }}
          <span>{{ group.entries.length }}</span>
        </strong>
        <button
          class="outline"
          :disabled="group.entries.length >= 256"
          @click="alter('add')"
          :aria-label="'添加' + title"
          :title="'添加' + title"
        >
          <Plus :size="15" />
          添加
        </button>
      </div>
      <GroupFilter
        v-model="query"
        :model="model"
        :count="choices.length"
        :total="group.entries.length"
        :hidden-selection="choices.some((r) => r.i === index) ? '' : row.name || '未命名'"
      />
      <div ref="list" class="group-list" :aria-label="title + '列表'">
        <button
          v-for="{ entry, i } in choices"
          :key="i"
          :aria-pressed="i === index"
          :aria-label="'编辑' + title + ' ' + (i + 1)"
          :title="hint(entry)"
          @click="select(i)"
        >
          <component :is="model ? Box : Folder" :size="17" />
          <span>
            <strong>{{ entry.name || '未命名' }}</strong>
            <small>{{ hint(entry).split(/[/\\]/).at(-1) }}</small>
          </span>
          <Star v-if="i === group.primary" :size="14" aria-label="默认" fill="currentColor" />
        </button>
      </div>
      <label class="entry-field note">
        备注
        <textarea
          rows="3"
          maxlength="2048"
          :value="group.note"
          placeholder="用途、版本或来源，可选"
          @input="group = { ...group, note: ($event.target as HTMLTextAreaElement).value }"
        />
      </label>
    </aside>
    <section class="group-fields">
      <div v-if="multiple" class="group-edit-head">
        <label class="entry-field">
          {{ title }}名称
          <input
            ref="nickname"
            :value="row.name"
            maxlength="80"
            @input="change({ name: ($event.target as HTMLInputElement).value })"
          />
        </label>
        <div class="group-options">
          <button
            :class="{ 'is-default': index === group.primary }"
            :disabled="index === group.primary"
            @click="alter('primary')"
          >
            <Star :size="15" :fill="index === group.primary ? 'currentColor' : 'none'" />
            {{ index === group.primary ? '默认' : '设为默认' }}
          </button>
          <button title="上移" aria-label="上移" :disabled="index === 0" @click="alter('up')">
            <ChevronUp :size="16" />
          </button>
          <button
            title="下移"
            aria-label="下移"
            :disabled="index === group.entries.length - 1"
            @click="alter('down')"
          >
            <ChevronDown :size="16" />
          </button>
          <button
            :title="model ? '复制路径组' : '复制设置，另选目录'"
            :aria-label="'复制' + title"
            :disabled="group.entries.length >= 256"
            @click="alter('copy')"
          >
            <Copy :size="15" />
          </button>
          <button
            class="danger"
            :aria-label="'移除' + title"
            :title="'移除' + title"
            :disabled="group.entries.length === 1"
            @click="removing = true"
          >
            <Trash2 :size="15" />
          </button>
        </div>
      </div>
      <label v-if="model" class="entry-field">
        底模类型
        <select
          :value="row.params[modelKey]"
          @change="
            change({ params: { ...row.params, [modelKey]: ($event.target as HTMLSelectElement).value } })
          "
        >
          <option v-for="m in snapshot.capabilities.components.base_models" :key="m.id" :value="m.id">
            {{ m.label }}
          </option>
        </select>
      </label>
      <p v-if="model && group.entries.length > 1" class="shared-base">
        同一模型的所有路径组共用底模类型。每次填入一组。
      </p>
      <PresetForm :key="index" :kind="kind" :params="row.params" @change="change({ params: $event })" />
      <Inventory :kind="kind" :payload="data" />
    </section>
  </div>
  <Modal v-if="removing" :title="'移除' + title" @close="removing = false">
    <p>将从此条目移除「{{ row.name }}」。磁盘上的文件会保留，保存条目后生效。</p>
    <template #footer>
      <button class="outline" @click="removing = false">取消</button>
      <button class="danger" @click="alter('delete')">确认移除</button>
    </template>
  </Modal>
</template>
