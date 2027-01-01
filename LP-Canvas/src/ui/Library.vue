<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { ref, computed } from 'vue'
import PixelGlyph from './PixelGlyph.vue'
import { classic } from '../theme'
import { LayoutGrid } from '@lucide/vue'
import NodeChoice from './NodeChoice.vue'
import { useNodeBrowse, nodeSections } from './nodeBrowse'
import { Search, ChevronDown, PanelLeftClose, BookMarked } from '@lucide/vue'
import { openPresets, canUsePresets } from '../flow/presetActions'
import { library, current, readonly } from '../flow/editor'
const emit = defineEmits<{ place: [kind: string] }>()
const needle = ref(''),
  closed = ref(new Set<string>())
const found = computed(() => nodeSections(needle.value))
const { preview, browse } = useNodeBrowse(needle)
function toggle(name: string) {
  if (needle.value) return
  if (closed.value.has(name)) closed.value.delete(name)
  else closed.value.add(name)
}
</script>
<template>
  <aside class="library pane" :aria-label="tx('节点库')" @keydown="browse">
    <div class="pane-title">
      <i v-if="classic" class="pixel-tile"><PixelGlyph name="grid" :size="14" /></i>
      <LayoutGrid v-else class="pane-icon" :size="17" aria-hidden="true" />
      <strong>{{ tx('节点库') }}</strong>
      <button :title="tx('收起节点库')" @click="library = false"><PanelLeftClose :size="16" /></button>
    </div>
    <label class="filter">
      <Search :size="15" />
      <input
        v-model="needle"
        :placeholder="tx('搜索节点')"
        :aria-label="tx('搜索节点')"
        aria-describedby="node-usage"
      />
    </label>
    <button
      v-if="canUsePresets && !readonly"
      class="my-presets"
      :title="tx('我的预设')"
      @click="openPresets('insert', [])"
    >
      <BookMarked :size="14" />
      {{ tx('我的预设') }}
    </button>
    <div id="node-usage" class="node-usage">
      {{ readonly ? tx('只读快照 · 可查看节点') : tx('点名称查看，点 + 添加') }}
    </div>
    <div class="scroll">
      <section v-for="g in found" :key="g.name">
        <button
          class="group"
          :aria-expanded="!!needle || !closed.has(g.name)"
          :disabled="!!needle"
          @click="toggle(g.name)"
        >
          <ChevronDown :size="14" :class="{ rotated: !needle && closed.has(g.name) }" />
          {{ tx(g.name) }}
          <small>{{ g.kinds.length }}</small>
        </button>
        <template v-if="!closed.has(g.name) || needle">
          <NodeChoice
            v-for="k in g.kinds"
            :key="k"
            :kind="k"
            v-model="preview"
            library
            :highlight="current?.kind === k"
            @add="emit('place', k)"
          />
        </template>
      </section>
      <p v-if="!found.length" class="tip" role="status">{{ tx('没有符合条件的节点') }}</p>
    </div>
  </aside>
</template>
