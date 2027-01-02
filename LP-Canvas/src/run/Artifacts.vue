<script setup lang="ts">
import { engineMessage } from '../i18n/engine.ts'
import { tx, messageMap } from '../i18n/core.ts'
import { computed, ref } from 'vue'
import { FileBox, History, RefreshCw, Copy, FileSearch } from '@lucide/vue'
import { available as canInspect, inspectWeights } from '../weights/state'
import { notify, online, snapshot } from '../client'
import Modal from '../ui/Modal.vue'
import ModeButtons from '../ui/ModeButtons.vue'
import { creating, derive } from './history'
import { bytes } from '../format'
import { data, error, loading, loadAssets } from './assets'
import { target, tab } from './state'
import { finished } from './protocol'
import { fullWeightPath, resultFiles, fileProblem, folderProblem } from './resultInfo'
import FileAvailability from './FileAvailability.vue'
import OutputFolder from './OutputFolder.vue'
const purposes: Record<string, string> = messageMap({
  manual: '手动保存',
  timer: '定时保存',
  stop: '停止保存',
  final: '最终状态',
  disk: '空间保护',
  validation: '验证中断',
  scheduled: '按计划保存',
})
const latest = computed(() => resultFiles(data.value, target.value?.plan.total_steps ?? 0))
const weight = computed(() => latest.value.weight)
const extension = ref<{ run: string; asset: string; step: number; per: number }>()
const rounds = ref(1),
  byEpoch = ref(true)
const extra = computed(() => rounds.value * (byEpoch.value ? (extension.value?.per ?? 0) : 1))
const resume = computed(() => (target.value?.status !== 'succeeded' ? latest.value.resume : undefined))
const weightPath = computed(() => fullWeightPath(target.value?.directory ?? '', weight.value?.path ?? ''))
const sections = computed(() => [
  { title: tx('导出权重'), icon: FileBox, items: data.value?.exports ?? [], state: false },
  { title: tx('续训检查点'), icon: History, items: data.value?.checkpoints ?? [], state: true },
])
async function copy(path: string, label: string) {
  if (!path) return
  try {
    await navigator.clipboard.writeText(path)
    notify(tx('{0}已复制', label))
  } catch {
    notify(tx('请手动复制路径'))
  }
}
</script>
<template>
  <div class="artifacts scroll" v-if="target">
    <div class="flex-row directory">
      <span>
        {{ target.directory || (finished(target.status) ? tx('未分配输出目录') : tx('等待分配输出目录')) }}
      </span>
      <OutputFolder :run="target" />
      <button
        v-if="target.directory"
        :title="tx('复制输出目录')"
        @click="copy(target.directory, tx('输出目录'))"
      >
        {{ folderProblem(data) ? tx('复制原路径') : tx('复制路径') }}
      </button>
      <button :disabled="loading" :title="tx('刷新产物')" @click="loadAssets">
        <RefreshCw :size="14" />
      </button>
    </div>
    <div v-if="!folderProblem(data)" class="task-documents">
      <button @click="tab = '快照'" :title="tx('查看提交时的工作流和生效参数')">
        {{ tx('工作流与参数') }}
      </button>
      <span v-for="name in data?.documents" :key="name">{{ name }}</span>
    </div>
    <FileAvailability />
    <p v-if="error" class="error">{{ error }}</p>
    <p v-else-if="loading && !data" role="status">{{ tx('正在读取产物…') }}</p>
    <p v-else-if="target.status === 'canceled'">
      {{ tx('任务在排队时已取消，未生成训练文件。可点「工作流与参数」导出提交时的内容。') }}
    </p>
    <template v-else-if="finished(target.status) && data">
      <div v-if="resume" class="recent-result recovery">
        <History :size="17" />
        <div>
          <strong>{{ tx('可续训 · 第 {0} 步', resume.step) }}</strong>
          <span>{{ tx('保留原计划，从第 {0} 步继续。新草稿需要重新预检。', resume.step + 1) }}</span>
        </div>
        <button
          class="outline"
          :disabled="!online || creating"
          @click="derive(target.id, 'state', resume.id)"
        >
          {{ tx('创建续训草稿') }}
        </button>
      </div>
      <div v-if="weight" class="recent-result weight">
        <FileBox :size="18" />
        <div>
          <strong>{{ tx('最新{0}权重 · 第 {1} 步', weight.ema ? ' EMA' : '', weight.step) }}</strong>
          <span :title="weightPath || weight.path">
            {{ weight.path.split('/').at(-1) }} · {{ bytes(weight.bytes) }}
          </span>
        </div>
        <div class="result-links">
          <OutputFolder :run="target" :item="weight" />
          <button v-if="weightPath" @click="copy(weightPath, tx('权重路径'))" :title="weightPath">
            <Copy :size="14" />
            {{ tx('复制权重路径') }}
          </button>
        </div>
      </div>
      <p
        v-if="
          !fileProblem(data) &&
          !weight &&
          !resume &&
          !loading &&
          !data.checkpoints.length &&
          !data.exports.length
        "
      >
        <template v-if="target.status === 'stopped' && !target.progress && !data.documents?.length">
          {{ tx('任务在首次更新前停止，输出目录可能为空。可点「工作流与参数」导出提交时的内容。') }}
        </template>
        <template v-else>
          {{ tx('本次没有已校验的权重或保存点。可在日志中核对停止位置和保存过程。') }}
        </template>
      </p>
    </template>
    <p v-if="!finished(target.status)">
      {{ tx('训练结束或正常停止后核验保存点与权重，采样图可在运行中查看。') }}
    </p>
    <template v-if="data">
      <p v-for="m in data.issues" :key="m" class="error">{{ engineMessage(m) }}</p>
      <p v-for="m in data.warnings" :key="m" class="warning">{{ engineMessage(m) }}</p>
      <p v-if="data.metrics?.sample_errors" class="warning">
        {{ tx('采样失败 {0} 次，请查看日志。', data.metrics.sample_errors) }}
      </p>
      <div v-for="group in folderProblem(data) ? [] : sections" :key="group.title" class="artifact-group">
        <h4>
          <component :is="group.icon" :size="15" />
          {{ group.title }} · {{ group.items.length }}
          <small v-if="group.state && data.retired_count">
            {{ tx('已按策略清理 {0} 个自动检查点', data.retired_count) }}
          </small>
        </h4>
        <div v-for="item in group.items" :key="item.path" class="artifact-item">
          <span>{{ tx('第 {0} 步', item.step) }}</span>
          <span class="path" :title="item.path">{{ item.path.split('/').at(-1) }}</span>
          <small>
            {{
              item.ema
                ? 'EMA'
                : item.inspect_only
                  ? tx('仅查看')
                  : group.state
                    ? (purposes[item.purpose ?? ''] ?? tx('完整状态'))
                    : tx('普通权重')
            }}
          </small>
          <small v-if="!group.state && item.bytes">{{ bytes(item.bytes) }}</small>
          <small class="digest" :title="item.sha256">{{ item.sha256?.slice(0, 10) }}</small>
          <button
            v-if="!group.state && item.id && canInspect"
            :title="tx('检查权重 · {0}', item.path)"
            :aria-label="tx('检查第 {0} 步{1} 权重', item.step, item.ema ? ' EMA' : '')"
            @click="
              inspectWeights({ run: target.id, asset: item.id, filename: item.path.split('/').at(-1) })
            "
          >
            <FileSearch :size="14" />
            {{ tx('检查') }}
          </button>

          <button
            v-if="
              item.id &&
              !item.inspect_only &&
              group.state &&
              item.step === target.plan.total_steps &&
              snapshot.capabilities.features.includes('extend_training')
            "
            class="outline"
            :disabled="!online || creating"
            @click="
              extension = {
                run: target.id,
                asset: item.id,
                step: item.step,
                per: target.plan.data_stages?.at(-1)?.steps_per_epoch ?? target.plan.steps_per_epoch,
              }
            "
          >
            {{ tx('追加训练') }}
          </button>
          <button
            v-else-if="item.id && !item.inspect_only"
            :disabled="!online || creating || (group.state && item.step >= target.plan.total_steps)"
            @click="derive(target.id, group.state ? 'state' : 'weights', item.id)"
          >
            {{
              group.state
                ? item.step >= target.plan.total_steps
                  ? tx('已达目标')
                  : tx('从此续训')
                : tx('用此权重初始化')
            }}
          </button>
          <OutputFolder :run="target" :item="item" :checkpoint="group.state" compact />
          <button
            v-if="!group.state && item.id && fullWeightPath(target.directory ?? '', item.path)"
            :title="tx('复制权重路径 · {0}', item.path)"
            :aria-label="tx('复制第 {0} 步{1} 权重路径', item.step, item.ema ? ' EMA' : '')"
            @click="copy(fullWeightPath(target.directory ?? '', item.path), tx('权重路径'))"
          >
            <Copy :size="14" />
          </button>
        </div>
      </div>
    </template>
    <Modal v-if="extension" :title="tx('追加训练')" @close="extension = undefined">
      <p>
        {{ tx('从第 {0} 步的完整检查点开始，保留优化器、数据顺序、随机状态和已有 EMA。', extension.step) }}
      </p>
      <div class="flex-row extension-amount">
        <ModeButtons
          :title="tx('追加训练单位')"
          :active="byEpoch ? 'epochs' : 'steps'"
          :choices="[
            { key: 'epochs', label: tx('轮次') },
            { key: 'steps', label: tx('步数') },
          ]"
          @choose="byEpoch = $event === 'epochs'"
        />
        <input
          type="number"
          min="1"
          :aria-label="tx('追加数量')"
          v-model.number="rounds"
          style="width: 8em"
        />
      </div>
      <p v-if="Number.isSafeInteger(extra) && extra > 0">
        {{ tx('追加 {0} 步，目标 {1} 步。每轮 {2} 步。', extra, extension.step + extra, extension.per) }}
      </p>
      <p class="warning">
        {{
          tx(
            '下一步按新总步数计算学习率与 EMA 窗口，学习率可能回升。旧任务保持原样，创建草稿后需要重新预检。',
          )
        }}
      </p>
      <template #footer>
        <button @click="extension = undefined">{{ tx('返回') }}</button>
        <button
          class="primary"
          :disabled="
            !Number.isSafeInteger(rounds) ||
            extra < 1 ||
            extension.step + extra > 100000000 ||
            creating ||
            extension.run !== target.id
          "
          @click="derive(extension.run, 'extend', extension.asset, extra)"
        >
          {{ tx('创建追加训练草稿') }}
        </button>
      </template>
    </Modal>
  </div>
</template>
<style scoped>
.extension-amount {
  flex-wrap: wrap;
}
.artifacts {
  font-size: 13px;
  color: var(--muted);
}
.task-documents {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 3px 12px;
  font-size: 12px;
  margin-bottom: 6px;
}
.task-documents button {
  color: var(--a);
  padding: 3px 0;
}
.task-documents span {
  font-family: var(--mono);
  user-select: all;
}
.directory {
  min-width: 0;
  flex-wrap: wrap;
  padding-bottom: 4px;
}
.directory span {
  flex: 1;
  overflow-wrap: anywhere;
  user-select: all;
}
.directory button,
.artifacts a {
  color: var(--a);
  font-size: 12px;
}
.recent-result {
  display: flex;
  align-items: center;
  gap: 8px;
  margin: 7px 0;
  padding: 9px 12px;
  color: var(--a);
  background: var(--raised);
  flex-wrap: wrap;
}
.recent-result > div:first-of-type {
  min-width: 0;
  flex: 1 1 185px;
}
.recent-result strong {
  font-weight: 600;
}
.recent-result span {
  display: block;
  font-size: 12px;
  margin-top: 2px;
  overflow-wrap: anywhere;
  color: var(--muted);
  user-select: all;
}
.recent-result button {
  color: var(--a);
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 12px;
  padding: 6px;
  white-space: nowrap;
}
.result-links {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}
.artifact-group h4 {
  display: flex;
  align-items: center;
  gap: 7px;
  color: var(--fg);
  margin: 12px 0 3px;
}
.artifact-item {
  border-top: 1px solid var(--line);
  padding: 7px 4px;
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.artifact-item .path {
  min-width: min(110px, 30%);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  flex: 1;
  color: var(--fg);
}
.artifact-item button {
  font-size: 12px;
  color: var(--a);
  padding: 3px;
}
.artifact-item small {
  font-size: 12px;
}
.digest {
  font-family: var(--mono);
}
@media (max-width: 600px) {
  .digest {
    display: none;
  }
  .artifact-item {
    gap: 8px;
    flex-wrap: wrap;
  }
  .artifact-item .path {
    min-width: 28%;
  }
}
</style>
