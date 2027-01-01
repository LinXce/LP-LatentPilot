<script setup lang="ts">
import { computed, defineAsyncComponent } from 'vue'
import { tx } from '../i18n/core.ts'
import { specs } from '../client'
import type { Params, Workflow } from '../flow/types'
import { canPreviewDataset, type Item } from './state'
import CollectionPicker from './CollectionPicker.vue'
import WorkflowPreview from './WorkflowPreview.vue'
import PresetPreview from './PresetPreview.vue'
import Inventory from './Inventory.vue'

const props = defineProps<{
  row: Item
  choice: Item
  graph?: Workflow
  showVersions: boolean
  paired: boolean
  effect: string
  trainsHoldout: boolean
}>()
const choiceIndex = defineModel<number>({ required: true })
const DatasetGallery = defineAsyncComponent(() => import('./DatasetGallery.vue'))
const PairGallery = defineAsyncComponent(() => import('./PairGallery.vue'))
const WorkflowVersions = defineAsyncComponent(() => import('./WorkflowVersions.vue'))

const gallery = computed(() => canPreviewDataset.value && props.choice.kind === 'dataset')
const unknown = computed(() => props.graph?.nodes.some((n) => specs.value[n.kind]?.version !== n.version))
</script>
<template>
  <template v-if="row.kind === 'workflow'">
    <WorkflowVersions
      v-if="graph && showVersions"
      :key="row.id + ':' + row.revision"
      :row="row"
      :graph="graph"
    />
    <WorkflowPreview v-else-if="graph" :graph="graph" />
    <p class="error" v-else>{{ tx('当前画布无法读取此工作流，原件已保留。') }}</p>
    <p v-if="unknown" class="shelf-warn">
      {{ tx('包含当前引擎不支持的节点，打开后请检查连线和节点版本。') }}
    </p>
  </template>
  <template v-else-if="paired && row.collection">
    <p v-if="row.issues.length" class="error">{{ tx('目录失效，请编辑并重新选择两端图片。') }}</p>
    <PairGallery v-else :key="row.id + ':' + row.revision" :group="row.collection" />
  </template>
  <template v-else>
    <template v-if="gallery && row.collection && row.collection.entries.length <= 1">
      <p v-if="row.collection.note" class="resource-note">{{ row.collection.note }}</p>
      <p
        v-if="
          row.collection.entries[0]?.name &&
          row.collection.entries[0].name !== tx('数据集 1') &&
          row.collection.entries[0].name !== row.name
        "
        class="shelf-effect"
      >
        {{ row.collection.entries[0].name }}
      </p>
    </template>
    <CollectionPicker v-else-if="row.collection" v-model="choiceIndex" :row="row" />

    <p v-if="effect" class="shelf-effect">{{ effect }}</p>
    <component
      :is="gallery ? DatasetGallery : 'div'"
      v-bind="gallery ? { params: choice.issues.length ? undefined : (choice.payload as Params) } : {}"
    >
      <PresetPreview :row="choice" :key="choiceIndex" :trains-holdout="trainsHoldout" />
      <Inventory
        v-if="!choice.issues.length || (row.collection?.entries.length ?? 0) > 1"
        :kind="row.kind"
        :payload="choice.payload as Params"
        :row="row"
        :index="choiceIndex"
        @select="choiceIndex = $event"
      />
    </component>
  </template>
</template>
