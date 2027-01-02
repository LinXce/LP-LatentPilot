<script setup lang="ts">
import { computed, toRef } from 'vue'
import { ArrowUp, ArrowDown } from '@lucide/vue'
import DataStages from './DataStages.vue'
import { datasetName } from '../library/datasetNames'
import { tx } from '../i18n/core.ts'
import { doc, edit, focus, select, readonly } from '../flow/editor'
import type { Block } from '../flow/types'
import { specs, notify, snapshot } from '../client'
import LayerSummary from './LayerSummary.vue'
import SharedInputs from './SharedInputs.vue'
import TrainingStages from './TrainingStages.vue'
import { grouped } from '../flow/valueLinks'
import { showLibrary, supportsPairs } from '../library/state'
import { isTextSlider } from '../flow/slider'
import DatasetPreviewButton from '../library/DatasetPreviewButton.vue'
import AccelerationPanel from './AccelerationPanel.vue'
import { describeLocation } from '../flow/resources'
import { LibraryBig, FileSearch } from '@lucide/vue'
import { available as canInspect, inspectWeights } from '../weights/state'
import { inspectionSource } from '../weights/branch'
import KernelRecipients from './KernelRecipients.vue'
import ModuleInputs from './ModuleInputs.vue'
import { effective } from '../flow/modules'
import { selectedRun, recentFor } from '../run/observers'
import { observe } from '../run/monitor'
import { statuses } from '../run/protocol'
import { users, isolate, targetFor, branchIndex } from '../flow/branches'

const props = defineProps<{ current: Block }>()
const current = toRef(props, 'current')
const records = computed(() =>
  current.value?.kind === 'train' ? recentFor(doc.value.id, current.value.id) : [],
)
const affected = computed(() => (current.value ? users(doc.value, current.value.id) : []))
const tasks = computed(() => doc.value.nodes.filter((n) => n.kind === 'train'))
const titleFor = (id: string) =>
  tasks.value.find((n) => n.id === id)?.label ||
  tx('训练 {0}', tasks.value.findIndex((n) => n.id === id) + 1)
const canIsolate = computed(() => affected.value.some((t) => t.id === doc.value.target))
function isolateHere() {
  try {
    const { nodes, edges, selected } = isolate(doc.value, current.value.id)
    edit({ nodes, edges })
    select(selected)
    focus.value = { fit: true }
  } catch (e) {
    notify(e)
  }
}
const incoming = computed(() => {
  const host = current.value
  if (host?.kind !== 'dataset') return []
  const { byId, incoming } = branchIndex(doc.value)
  return (incoming.get(host.id) ?? [])
    .filter((e) => e.port === 'subset' && byId.get(e.source)?.kind === 'subset')
    .map((edge) => {
      const source = byId.get(edge.source)
      const ref = source?.params['data.directory']
      const { path, unbound } = describeLocation(typeof ref === 'string' ? ref : '')
      const folder = unbound ? tx('目录未绑定') : path.split(/[/\\]/).filter(Boolean).at(-1)
      const name =
        (typeof ref === 'string' && datasetName(ref, source?.dataset_id)) ||
        source?.label?.trim() ||
        folder ||
        tx('未选择目录')
      return { edge, name, path }
    })
})
function reorder(i: number, delta: number) {
  const edges = [...doc.value.edges],
    a = edges.indexOf(incoming.value[i].edge),
    b = edges.indexOf(incoming.value[i + delta].edge)
  if (a < 0 || b < 0 || readonly.value) return
  ;[edges[a], edges[b]] = [edges[b], edges[a]]
  edit({ edges })
}
const moduleHost = computed(() => {
  const hosts = current.value && specs.value[current.value.kind]?.module?.hosts
  if (hosts) return hosts.map((s) => specs.value[s]?.title ?? s).join(tx('或'))
  const kind = current.value && specs.value[current.value.kind]?.module?.host
  if (current.value?.kind === 'layers') return tx('新建 LoRA 或分层训练策略')
  return kind && specs.value[kind]?.title
})
const connectedHosts = computed(() =>
  current.value && moduleHost.value
    ? (branchIndex(doc.value).outgoing.get(current.value.id)?.length ?? 0)
    : 0,
)
const microbatch = computed(() => {
  const n = current.value
  if (!n || !['train', 'batch'].includes(n.kind)) return
  const p = effective(doc.value, n)
  const size = Number(p['training.batch_size'] ?? 1),
    steps = Number(p['training.gradient_accumulation_steps'] ?? 1)
  return { size, steps, total: size * steps }
})
</script>
<template>
  <div class="inspector-context">
    <button
      v-if="
        !readonly &&
        current.version === specs[current.kind]?.version &&
        (['model', 'subset', 'dataset'].includes(current.kind) ||
          (supportsPairs && current.kind === 'slider' && !isTextSlider(current.params)))
      "
      class="outline shelf-action"
      aria-haspopup="dialog"
      @click="showLibrary(current.kind === 'model' ? 'model' : 'dataset', current.id)"
    >
      <LibraryBig :size="15" />
      {{
        current.kind === 'model'
          ? tx('从模型库选用')
          : current.kind === 'slider'
            ? tx('从数据集库选择配对图片')
            : current.kind === 'dataset'
              ? tx('从数据集库添加')
              : tx('从数据集库选用')
      }}
    </button>
    <DatasetPreviewButton
      v-if="current.kind === 'subset' && current.version === specs[current.kind]?.version"
      :params="effective(doc, current, specs)"
    />
    <AccelerationPanel v-if="current.kind === 'runtime'" :node="current" />
    <button
      v-if="current.kind === 'weights' && canInspect"
      class="outline"
      @click="inspectWeights(inspectionSource(doc, current))"
    >
      <FileSearch :size="15" />
      {{ tx('检查权重') }}
    </button>
    <DataStages
      v-if="
        ['train', 'data_stage', 'data_schedule'].includes(current.kind) &&
        snapshot.capabilities.features.includes('data_stages')
      "
      :key="current.id"
      :host="current"
    />
    <TrainingStages v-if="current.kind === 'train'" :task="current" />
    <p v-if="current.kind === 'train_stage'" class="tip">
      {{
        tx(
          '串联在微调算法与训练任务之间。仅更新所选范围内的权重，学习率、曲线、预热留空时随优化器，填 0 步停用本段预热。首段初始化优化器，后续段可继承上一段仍在训练的参数状态。',
        )
      }}
    </p>
    <SharedInputs :host="current" />
    <LayerSummary
      v-if="['adapter', 'new_lora', 'layers', 'layer_group'].includes(current.kind)"
      :flow="doc"
      :node="current"
    />
    <p v-if="microbatch" class="tip batch-upper">
      {{
        tx(
          '每次更新最多 {0} × {1} = {2} 个样本。实际数量受分桶、动态批次和尾批影响。',
          microbatch.size,
          microbatch.steps,
          microbatch.total,
        )
      }}
    </p>
    <p class="tip" v-if="current.kind === 'validation'">
      {{
        tx(
          '按图片内容固定划分。也可以在「数据集」中启用「仅用于验证」，此处比例保持 0。每次使用同一批图片和噪声。',
        )
      }}
    </p>
    <p class="tip" v-if="current.kind === 'grad_monitor'">
      {{ tx('间隔设为正数后，可在训练曲线的指标面板查看分层梯度与权重变化。仅 LoRA 支持输入通道统计。') }}
    </p>
    <p class="tip" v-if="current.kind === 'comparison'">
      {{
        tx('接收多个训练任务的指标，也可对比同一分支的历史记录。比较时读取提交快照，草稿修改不会改变历史。')
      }}
    </p>
    <p class="tip" v-if="current.kind === 'layer_group'">
      {{
        tx(
          '未填的 Rank 和 Alpha 沿用「新建 LoRA」，学习率跟随各任务的优化器。同一层的同一投影只能分给一组。',
        )
      }}
    </p>
    <p class="tip" v-if="grouped(doc, current)">
      {{ tx('仅训练各分组选择的范围。断开所有分组后恢复本节点的训练范围。') }}
    </p>
    <ModuleInputs :host="current" />
    <KernelRecipients
      v-if="
        specs[current.kind]?.module?.host === 'kernels' ||
        ['kernels', 'muon_kernel', 'transfer'].includes(current.kind)
      "
      :node="current"
    />
    <p v-if="moduleHost" class="module-note">
      <template v-if="connectedHosts">
        {{
          tx(
            '已接入 {0} 个「{1}」{2}',
            connectedHosts,
            moduleHost,
            affected.length ? tx(' · {0} 个训练目标', affected.length) : '',
          )
        }}
      </template>
      <template v-else>{{ tx('尚未连接。请将输出接入「{0}」。', moduleHost) }}</template>
    </p>
    <p v-if="moduleHost && specs[current.kind]?.module?.host === 'model'" class="tip">
      {{ tx('可指定本地分件，留空时沿用底模的搜索目录和补件设置。') }}
    </p>
    <p v-if="current.kind === 'runtime' && !affected.length" class="warning hint">
      {{ tx('将「加速」输出连到训练任务的「训练加速」输入，设置才会生效。') }}
    </p>
    <div v-if="records.length && !readonly" class="branch-info">
      {{ tx('画布观察记录') }}
      <select
        :aria-label="tx('画布观察记录')"
        :value="selectedRun(doc.id, current.id) ?? records[0]?.id"
        @change="observe(($event.target as HTMLSelectElement).value, true)"
      >
        <option v-for="r in records" :value="r.id" :key="r.id">
          {{ r.id.slice(0, 7) }} · {{ r.name }} · {{ statuses[r.status] }}
        </option>
      </select>
    </div>
    <div v-if="current.origin" class="branch-info">
      {{
        tx(
          '来源 {0} · {1} 步 {2}',
          current.origin.run_id.slice(0, 8),
          current.origin.step,
          current.origin.ema ? ' · EMA' : '',
        )
      }}
      <span :title="current.origin.sha256">SHA-256　{{ current.origin.sha256.slice(0, 16) }}…</span>
      <span>
        {{ current.kind === 'state' ? tx('恢复完整状态，保留总目标') : tx('权重初始化，从第 0 步开始') }}
      </span>
    </div>
    <div v-if="affected.length > 1" class="branch-info">
      <span>{{ tx('修改会影响 {0}', affected.map((t) => titleFor(t.id)).join(tx('、'))) }}</span>
      <button class="outline" :disabled="readonly || !canIsolate" @click="isolateHere">
        {{ tx('只给此分支复制') }}
      </button>
    </div>
    <button
      v-else-if="affected.length && targetFor(doc, current) !== doc.target"
      :disabled="readonly"
      class="branch-info"
      @click="edit({ target: targetFor(doc, current) })"
    >
      {{ tx('切换到 {0} 分支', titleFor(affected[0].id)) }}
    </button>
    <div v-if="current.kind === 'dataset' && incoming.length > 1">
      <div class="section-name">{{ tx('数据集顺序') }}</div>
      <div v-for="(row, j) in incoming" :key="row.edge.source" class="flex-row dataset-order">
        <span :title="row.path || row.name">{{ j + 1 }} · {{ row.name }}</span>
        <button
          :title="tx('上移数据集')"
          :aria-label="tx('上移数据集 {0}', row.name)"
          :disabled="!j || readonly"
          @click="reorder(j, -1)"
        >
          <ArrowUp :size="14" />
        </button>
        <button
          :title="tx('下移数据集')"
          :aria-label="tx('下移数据集 {0}', row.name)"
          :disabled="j === incoming.length - 1 || readonly"
          @click="reorder(j, 1)"
        >
          <ArrowDown :size="14" />
        </button>
      </div>
    </div>
  </div>
</template>
