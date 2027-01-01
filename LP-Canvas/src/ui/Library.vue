<script setup lang="ts">
import { ref, computed } from 'vue'
import PixelGlyph from './PixelGlyph.vue'
import { current } from '../flow/editor'
import { Search, ChevronDown, PanelLeftClose, Plus, History, Workflow } from '@lucide/vue'
import { groups, color, icons } from '../flow/visual'
import { specs, notify, snapshot } from '../client'
import { library, replace, readonly } from '../flow/editor'
import { availableTemplates } from '../flow/templates'
import { getRecent, recent } from '../flow/storage'
import { label } from '../flow/labels'
function openRecent(k: string) {
  try {
    replace(getRecent(k))
  } catch (e) {
    notify(e)
  }
}
const index = computed(() => {
  const names: Record<string, string> = {}
  for (const c of Object.values(snapshot.value.catalogs))
    for (const [key, f] of Object.entries(c.fields))
      names[f.owner] = (names[f.owner] || '') + ' ' + key + ' ' + label(key)
  return names
})
const emit = defineEmits<{ place: [kind: string] }>()
const needle = ref(''),
  closed = ref(new Set<string>())
const found = computed(() =>
  groups
    .map((g) => ({
      ...g,
      kinds: g.kinds.filter(
        (k) =>
          specs.value[k] &&
          (
            k +
            specs.value[k].title +
            (index.value[k] || '') +
            (specs.value[k]?.module?.fields.map((f) => f + ' ' + label(f)).join(' ') ?? '') +
            (k === 'adapter' ? 'lora lokr' : k === 'model' ? 'moss sft base' : '')
          )
            .toLowerCase()
            .includes(needle.value.toLowerCase()),
      ),
    }))
    .filter((g) => g.kinds.length),
)
function drag(e: DragEvent, k: string) {
  e.dataTransfer?.setData('lp-kind', k)
}
</script>
<template>
  <aside class="library pane">
    <div class="pane-title">
      <i class="pixel-tile"><PixelGlyph name="grid" :size="14" /></i>
      <strong>节点库</strong>
      <button title="收起节点库" @click="library = false"><PanelLeftClose :size="16" /></button>
    </div>
    <label class="filter">
      <Search :size="15" />
      <input
        v-model="needle"
        placeholder="搜索节点"
        @keydown.enter="found.length && emit('place', found[0].kinds[0])"
      />
    </label>
    <div class="scroll">
      <section v-for="g in found" :key="g.name">
        <button class="group" @click="closed.has(g.name) ? closed.delete(g.name) : closed.add(g.name)">
          <ChevronDown :size="14" :class="{ rotated: closed.has(g.name) }" />
          {{ g.name }}
          <small>{{ g.kinds.length }}</small>
        </button>
        <template v-if="!closed.has(g.name) || needle">
          <button
            v-for="k in g.kinds"
            :key="k"
            class="entry"
            :class="{ highlight: current?.kind === k }"
            :disabled="readonly"
            :data-kind="k"
            :draggable="!readonly"
            @dragstart="drag($event, k)"
            @click="emit('place', k)"
          >
            <component
              :is="icons[k]"
              :size="17"
              :color="current?.kind === k && !readonly ? 'currentColor' : color(k)"
            />
            {{ specs[k].title }}
            <Plus :size="14" />
          </button>
        </template>
      </section>
      <section v-if="!needle && !readonly" class="workflows">
        <details>
          <summary>
            <Workflow :size="14" />
            工作流模板
          </summary>
          <button
            v-for="t in availableTemplates(snapshot.capabilities.features)"
            :key="t.title"
            @click="replace(t.create())"
          >
            {{ t.title }}
          </button>
        </details>
        <details v-if="recent.length">
          <summary>
            <History :size="14" />
            最近工作流
          </summary>
          <button v-for="item in recent" :key="item.key" @click="openRecent(item.key)">
            <span>{{ item.name }}</span>
          </button>
        </details>
      </section>
      <p v-if="!found.length" class="tip">没有符合条件的节点</p>
    </div>
  </aside>
</template>
