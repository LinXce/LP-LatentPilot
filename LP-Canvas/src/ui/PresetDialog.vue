<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { Search, Blocks, BookmarkPlus, Check } from '@lucide/vue'
import { api, notify, snapshot, specs } from '../client'
import { doc, edit, readonly, selected, selectionEdge } from '../flow/editor'
import { parameterRows } from '../flow/parameterRows'
import { attachedTitle } from './presetTitles'
import { inlineParams } from '../flow/modules'
import { display, label } from '../flow/labels'
import { id } from '../flow/graph'
import { wrapNodes } from '../flow/subflows'
import { fragment, portable } from '../flow/presets'
import { pinSlot, type PresetRequest } from '../flow/presetActions'
import { fieldsFor } from '../flow/fields'
import Modal from './Modal.vue'
import PresetList from './PresetList.vue'

const props = defineProps<{ request: PresetRequest }>()
const emit = defineEmits<{ close: [] }>()
const { ids, mode, page, revision } = props.request
const picked = new Set(ids)
const nodes = doc.value.nodes.filter((n) => picked.has(n.id))
const first = nodes[0]
const multiple = nodes.length > 1
const editing =
  multiple &&
  first.group &&
  nodes.every((n) => n.group === first.group && n.bundle) &&
  doc.value.nodes.filter((n) => n.group === first.group).length === nodes.length
const title =
  mode === 'wrap'
    ? editing
      ? '编辑子工作流'
      : '封装为子工作流'
    : mode === 'save'
      ? '保存为预设'
      : mode === 'apply'
        ? '应用预设'
        : '我的预设'
const name = ref(editing ? first.bundle!.name : !multiple && first?.label ? first.label : '')
const filter = ref('')
const error = ref('')
const busy = ref(false)
const saving = mode === 'save' || mode === 'wrap'
const choices = saving
  ? nodes.map((n) => {
      const explicit = inlineParams(doc.value, n, specs.value)
      const rows = parameterRows(n)
      const selected = new Set(n.bundle?.fields.map(pinSlot))
      const fields = fieldsFor(n)
      const offered = rows
        .filter((row) => multiple || portable(row.key, row.f))
        .map((row) => ({
          key: row.key,
          value: row.value,
          implicit: !(row.key in explicit),
          checked: multiple
            ? n.bundle
              ? selected.has(pinSlot(row.key)) ||
                !!(row.interval && (selected.has(row.interval.steps) || selected.has(row.interval.epochs)))
              : row.order < 3 && row.allowed
            : row.key in explicit,
        }))
      if (!multiple)
        for (const [k, v] of Object.entries(explicit)) {
          if (portable(k, fields[k]) && !offered.some((o) => o.key === k))
            offered.push({ key: k, value: v, implicit: false, checked: true })
        }
      return { node: n, offered }
    })
  : []
const keys = ref(
  new Set(choices.flatMap((g) => g.offered.filter((r) => r.checked).map((r) => g.node.id + ':' + r.key))),
)
const groups = computed(() => {
  const needle = filter.value.trim().toLowerCase()
  return choices
    .map((g) => ({
      ...g,
      offered: g.offered.filter((r) =>
        [attachedTitle(g.node), label(r.key), r.key].some((t) => t.toLowerCase().includes(needle)),
      ),
    }))
    .filter((g) => g.offered.length)
})
const missing = computed(() => readonly.value || doc.value.id !== page || doc.value.revision !== revision)
watch(name, () => (error.value = ''))
async function submit() {
  if (busy.value || missing.value || !name.value.trim()) return
  busy.value = true
  try {
    const pins = Object.fromEntries(
      choices.map((g) => [
        g.node.id,
        g.offered.filter((r) => keys.value.has(g.node.id + ':' + r.key)).map((r) => r.key),
      ]),
    )
    if (mode === 'wrap') {
      const next = wrapNodes(
        doc.value.nodes,
        picked,
        editing ? first.group! : id(),
        name.value,
        pins,
        editing ? first.bundle!.compact : true,
      )
      if (!edit({ nodes: next })) throw Error('未能封装节点')
      selected.value = ids
      selectionEdge.value = ''
    } else {
      const params = multiple
        ? undefined
        : Object.fromEntries(
            choices[0].offered.filter((r) => pins[first.id].includes(r.key)).map((r) => [r.key, r.value]),
          )
      const payload = fragment(doc.value, nodes, name.value, snapshot.value, pins, params)
      await api('/library/save', { kind: 'preset', name: payload.name, payload })
      notify('已保存到「节点库 · 我的预设」')
    }
    emit('close')
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    busy.value = false
  }
}
</script>
<template>
  <PresetList
    v-if="!saving"
    :request="request"
    :target="mode === 'apply' ? first : undefined"
    @close="emit('close')"
  />
  <Modal
    v-else
    class="preset-window edit-preset"
    :title="title"
    :close-locked="busy"
    @close="emit('close')"
  >
    <section class="preset-main">
      <label class="preset-name">
        {{ mode === 'wrap' ? '子工作流名称' : '预设名称' }}
        <input
          autofocus
          v-model="name"
          maxlength="120"
          :placeholder="multiple ? '例如　我的训练策略' : '例如　' + attachedTitle(first) + ' · 常用'"
          @keydown.enter.prevent="!$event.isComposing && submit()"
        />
      </label>
      <p v-if="mode === 'wrap'">保留 {{ nodes.length }} 个节点及原有连线。勾选折叠后要直接编辑的参数。</p>
      <p v-else-if="multiple">
        保存
        {{ nodes.length }}
        个节点的设置和内部连线。勾选常用参数，插入时在卡片上显示。路径、续训来源和隐藏草稿不随预设保存。
      </p>
      <p v-else>只保存勾选的参数。路径、外部输入和隐藏草稿不带入其他工作流。</p>
      <label class="preset-filter">
        <Search :size="15" />
        <input v-model="filter" aria-label="筛选预设参数" placeholder="搜索参数名或节点" />
      </label>
      <div class="preset-options">
        <section v-for="g in groups" :key="g.node.id">
          <h4>{{ attachedTitle(g.node) }}</h4>
          <label class="preset-option" v-for="r in g.offered" :key="r.key" :title="r.key">
            <input type="checkbox" v-model="keys" :value="g.node.id + ':' + r.key" />
            <span>{{ label(r.key) }}</span>
            <small v-if="r.implicit">默认</small>
            <b>{{ display(r.value) || '未设置' }}</b>
          </label>
        </section>
        <p v-if="!groups.length">
          {{
            filter
              ? '没有匹配的参数'
              : multiple
                ? '可直接封装，展开后查看内部节点。'
                : '这个节点没有可保存的独立参数。'
          }}
        </p>
      </div>
      <p v-if="error || missing" class="problem" role="alert">
        {{ error || '工作流已更改，请重新打开。' }}
      </p>
    </section>
    <template #footer>
      <span class="count">{{ multiple ? '常用' : '已选' }} {{ keys.size }} 项</span>
      <button
        class="primary"
        :disabled="busy || missing || !name.trim() || (!multiple && !keys.size)"
        @click="submit"
      >
        <component :is="mode === 'save' ? BookmarkPlus : editing ? Check : Blocks" :size="15" />
        {{ mode === 'save' ? '保存预设' : editing ? '应用更改' : '封装节点' }}
      </button>
    </template>
  </Modal>
</template>
<style>
.modal.preset-window {
  width: min(720px, 95vw);
}
.preset-window .preset-main {
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.preset-window p {
  font-size: 13px;
  line-height: 1.65;
  margin: 0;
  color: var(--muted);
}
.preset-window .problem {
  color: var(--error);
  white-space: pre-wrap;
}
.preset-window h4 {
  margin: 0 0 5px;
  font-size: 14px;
}
.preset-window .preset-filter,
.preset-window .preset-name {
  display: flex;
  align-items: center;
  gap: 10px;
  white-space: nowrap;
}
.preset-window .preset-filter {
  padding: 0 9px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--muted);
}
.preset-window .preset-filter:focus-within {
  border-color: var(--a);
}
.preset-window .preset-filter input {
  border: none;
  box-shadow: none;
  outline: none;
  padding-inline: 0;
}
.preset-window input:not([type='checkbox']) {
  min-width: 0;
  flex: 1;
}
.preset-options {
  border: 1px solid var(--line);
  overflow: auto;
  max-height: min(42vh, 435px);
  padding: 12px;
  background: var(--surface);
}
.preset-options section + section {
  border-top: 1px solid var(--line);
  margin-top: 10px;
  padding-top: 12px;
}
.preset-option {
  display: flex;
  align-items: center;
  gap: 9px;
  padding: 7px;
  font-size: 13px;
  min-height: 34px;
  cursor: pointer;
}
.preset-option:hover {
  background: var(--raised);
}
.preset-option small,
.preset-window .count {
  color: var(--muted);
  font-size: 12px;
}
.preset-window .count {
  margin-right: auto;
}
.preset-option b {
  font-weight: 500;
  font-variant-numeric: tabular-nums;
  margin-left: auto;
  color: var(--a);
  max-width: 46%;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
</style>
