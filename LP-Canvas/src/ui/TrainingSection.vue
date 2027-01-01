<script setup lang="ts">
import { computed } from 'vue'
import type { PanelSection } from './useTrainingPanel'
import { stableFields } from '../flow/parameterSearch'
import { icons, color } from '../flow/visual'
import { tx } from '../i18n/core.ts'
import { Share2, ChevronUp, ChevronDown, ChevronRight } from '@lucide/vue'
import { focusSetting } from './setup'
import ResourceActions from './ResourceActions.vue'
import ParameterFields from './ParameterFields.vue'
import AccelerationPanel from './AccelerationPanel.vue'

const props = defineProps<{ entry: PanelSection; collapsible: boolean }>()
const fields = computed<PanelSection['visible']>((previous) => stableFields(props.entry.visible, previous))
defineEmits<{ toggle: [id: string]; activate: [id: string] }>()
</script>
<template>
  <section
    class="training-section"
    :data-section="entry.node.id"
    @focusin="$emit('activate', entry.node.id)"
    :aria-label="entry.name"
  >
    <header class="parameter-heading">
      <component
        :is="icons[entry.node.kind] || icons.unknown"
        :size="19"
        :style="{ color: color(entry.node.kind) }"
      />
      <h3>{{ entry.name }}</h3>
      <span v-if="entry.inactive" class="inactive-note">{{ tx('不参与当前分支') }}</span>
      <span
        v-if="entry.shared > 1"
        class="shared-note"
        :title="tx('此节点由多个目标共用，修改会影响这些目标')"
      >
        <Share2 :size="13" />
        {{ tx('影响 {0} 个目标', entry.shared) }}
      </span>
      <div class="grow" />
      <ResourceActions :node="entry.node" />
      <button
        v-if="collapsible && entry.extra"
        class="form-more"
        :aria-expanded="entry.showAll"
        :aria-label="tx('{0}的更多参数', (entry.showAll ? tx('收起') : tx('展开')) + entry.name)"
        @click="$emit('toggle', entry.node.id)"
      >
        {{ tx('{0}详细设置 · {1} 项', entry.showAll ? tx('收起') : tx('展开'), entry.extra) }}
        <small v-if="entry.extraChanged">{{ tx('已改 {0}', entry.extraChanged) }}</small>
        <component :is="entry.showAll ? ChevronUp : ChevronDown" :size="14" />
      </button>
    </header>
    <AccelerationPanel v-if="entry.node.kind === 'runtime'" :node="entry.node" />
    <p v-for="(issue, i) in entry.warnings" :key="i" class="form-warning">
      {{ issue.message }}
      <button
        v-if="issue.field && entry.rows.some((row) => row.key === issue.field)"
        @click="focusSetting(entry.node.id, issue.field)"
      >
        {{ tx('定位参数') }}
        <ChevronRight :size="13" />
      </button>
    </p>
    <div class="parameter-grid" :class="{ trio: entry.visible.length === 3 }">
      <ParameterFields :current="entry.node" :fields="fields" :prefix="'section-' + entry.node.id + '-'" />
    </div>
    <button v-if="!entry.visible.length" class="outline" @click="$emit('toggle', entry.node.id)">
      {{ tx('查看本组参数') }}
    </button>
  </section>
</template>
