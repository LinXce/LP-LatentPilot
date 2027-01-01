<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref, nextTick } from 'vue'
import { ChevronUp, ChevronDown, Plus, Copy, Trash2, Star, Folder, Box } from '@lucide/vue'
import { label } from '../flow/labels'
import { modelKey } from '../flow/catalog'
import { resolved } from '../flow/resources'
import { snapshot } from '../client'
import {
  changeOrder,
  representative,
  modifyEntry,
  cleaned,
  type CollectionError,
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
import ParamSelect from '../ui/ParamSelect.vue'

const props = defineProps<{ kind: PresetKind; multiple: boolean; active?: number }>()
const group = defineModel<Collection>({ required: true })
const index = ref(props.active ?? group.value.primary)
const removing = ref(false)
const details = ref(false)
const expanded = computed(() => props.multiple && (details.value || group.value.entries.length > 1))
const model = props.kind === 'model'
const title = computed(() => (model ? tx('路径组') : tx('数据集')))
const row = computed(() => group.value.entries[index.value])
const data = computed(() => cleaned(props.kind, row.value.params))
const list = ref<HTMLElement>()
const { query, choices } = useChoiceFilter(() => group.value.entries)
useChoiceList(list, index, () => choices.value)
const nickname = ref<HTMLInputElement>()
const panel = ref<HTMLElement>()
async function reveal({ index: i, field }: Pick<CollectionError, 'index' | 'field'>) {
  query.value = ''
  select(i)
  if (field === 'name') details.value = true
  await nextTick()
  const input =
    field === 'name'
      ? nickname.value
      : panel.value?.querySelector<HTMLElement>(
          '[id="in-' + field + '"], [aria-label="' + label(field) + '"]',
        )
  const options = input?.closest('details')
  if (options) options.open = true
  input?.scrollIntoView({ block: 'nearest' })
  input?.focus({ preventScroll: true })
}
defineExpose({ reveal })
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
  return path ? resolved(path) : tx('等待绑定')
}
</script>
<template>
  <div class="group-editor" :class="{ single: !expanded }">
    <aside v-if="expanded" class="group-index">
      <div class="group-index-head">
        <strong>
          {{ model ? tx('模型路径组') : tx('数据集列表') }}
          <span>{{ group.entries.length }}</span>
        </strong>
        <button
          class="outline"
          :disabled="group.entries.length >= 256"
          @click="alter('add')"
          :aria-label="tx('添加{0}', title)"
          :title="tx('添加{0}', title)"
        >
          <Plus :size="15" />
          {{ tx('添加') }}
        </button>
      </div>
      <GroupFilter
        v-model="query"
        :model="model"
        :count="choices.length"
        :total="group.entries.length"
        :hidden-selection="choices.some((r) => r.i === index) ? '' : row.name || tx('未命名')"
      />
      <div ref="list" class="group-list" :aria-label="tx('{0}列表', title)">
        <button
          v-for="{ entry, i } in choices"
          :key="i"
          :aria-pressed="i === index"
          :aria-label="tx('编辑{0} {1}', title, i + 1)"
          :title="hint(entry)"
          @click="select(i)"
        >
          <component :is="model ? Box : Folder" :size="17" />
          <span>
            <strong>{{ entry.name || tx('未命名') }}</strong>
            <small>{{ hint(entry).split(/[/\\]/).at(-1) }}</small>
          </span>
          <Star v-if="i === group.primary" :size="14" :aria-label="tx('默认')" fill="currentColor" />
        </button>
      </div>
      <div class="entry-field note">
        <span>{{ tx('备注') }}</span>
        <textarea
          :aria-label="tx('备注')"
          rows="3"
          maxlength="2048"
          :value="group.note"
          :placeholder="tx('用途、版本或来源，可选')"
          @input="group = { ...group, note: ($event.target as HTMLTextAreaElement).value }"
        />
      </div>
    </aside>
    <section class="group-fields" ref="panel">
      <div v-if="expanded" class="group-edit-head">
        <div class="entry-field">
          <span>{{ tx('{0}名称', title) }}</span>
          <input
            ref="nickname"
            :aria-label="tx('{0}名称', title)"
            :value="row.name"
            maxlength="80"
            @input="change({ name: ($event.target as HTMLInputElement).value })"
          />
        </div>
        <div class="group-options">
          <button
            :class="{ 'is-default': index === group.primary }"
            :disabled="index === group.primary"
            @click="alter('primary')"
          >
            <Star :size="15" :fill="index === group.primary ? 'currentColor' : 'none'" />
            {{ index === group.primary ? tx('默认') : tx('设为默认') }}
          </button>
          <button :title="tx('上移')" :aria-label="tx('上移')" :disabled="index === 0" @click="alter('up')">
            <ChevronUp :size="16" />
          </button>
          <button
            :title="tx('下移')"
            :aria-label="tx('下移')"
            :disabled="index === group.entries.length - 1"
            @click="alter('down')"
          >
            <ChevronDown :size="16" />
          </button>
          <button
            :title="model ? tx('复制路径组') : tx('复制设置，另选目录')"
            :aria-label="tx('复制{0}', title)"
            :disabled="group.entries.length >= 256"
            @click="alter('copy')"
          >
            <Copy :size="15" />
          </button>
          <button
            class="danger"
            :aria-label="tx('移除{0}', title)"
            :title="tx('移除{0}', title)"
            :disabled="group.entries.length === 1"
            @click="removing = true"
          >
            <Trash2 :size="15" />
          </button>
        </div>
      </div>
      <div v-if="model" class="entry-field">
        <span>{{ tx('底模类型') }}</span>
        <ParamSelect
          :aria-label="tx('底模类型')"
          :value="row.params[modelKey]"
          @change="
            change({ params: { ...row.params, [modelKey]: ($event.target as HTMLSelectElement).value } })
          "
        >
          <option v-for="m in snapshot.capabilities.components.base_models" :key="m.id" :value="m.id">
            {{ m.label }}
          </option>
        </ParamSelect>
      </div>
      <p v-if="model && group.entries.length > 1" class="shared-base">
        {{ tx('同一模型的所有路径组共用底模类型。每次填入一组。') }}
      </p>
      <PresetForm :key="index" :kind="kind" :params="row.params" @change="change({ params: $event })" />
      <Inventory :kind="kind" :payload="data" />
      <div class="single-actions" v-if="multiple && group.entries.length === 1">
        <button :aria-expanded="expanded" @click="details = !details">
          {{ expanded ? tx('收起分组') : group.note ? tx('分组与备注 · 已填写') : tx('分组与备注') }}
        </button>
        <template v-if="!expanded">
          <button @click="alter('copy')" :title="model ? tx('复制路径组') : tx('复制设置，另选目录')">
            <Copy :size="14" />
            {{ tx('复制{0}', title) }}
          </button>
          <button @click="alter('add')">
            <Plus :size="15" />
            {{ tx('添加{0}', title) }}
          </button>
        </template>
      </div>
    </section>
  </div>
  <Modal v-if="removing" :title="tx('移除{0}', title)" @close="removing = false">
    <p>{{ tx('将从此条目移除「{0}」。磁盘上的文件会保留，保存条目后生效。', row.name) }}</p>
    <template #footer>
      <button class="outline" @click="removing = false">{{ tx('取消') }}</button>
      <button class="danger" @click="alter('delete')">{{ tx('确认移除') }}</button>
    </template>
  </Modal>
</template>
