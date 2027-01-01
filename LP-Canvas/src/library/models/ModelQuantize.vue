<script setup lang="ts">
import { engineMessage } from '../../i18n/engine.ts'
import { tx } from '../../i18n/core.ts'
import { computed } from 'vue'
import { HardDrive, Shrink, ArrowRight, FolderOpen, RefreshCw, X, CircleCheck, Cpu } from '@lucide/vue'
import { bytes } from '../../format'
import PathPicker from '../../ui/PathPicker.vue'
import ParamSelect from '../../ui/ParamSelect.vue'
import ModeButtons from '../../ui/ModeButtons.vue'
import type { Item } from '../state'
import { phases, useQuantize } from './quantize'

const props = defineProps<{ item?: Item; index: number; showProgress: boolean }>()
const emit = defineEmits<{
  busy: [value: boolean]
  done: [message: string, key?: string]
  follow: [job: string]
}>()
const {
  component,
  supportsText,
  choices,
  mode,
  folder,
  index,
  editing,
  plan,
  progress,
  busy,
  error,
  checking,
  disconnected,
  previewError,
  running,
  percent,
  allowed,
  start,
  cancel,
  edit,
  refresh,
} = useQuantize(
  props,
  (v) => emit('busy', v),
  (job) => emit('follow', job),
)
const components = [
  {
    key: 'transformer',
    get label() {
      return tx('底模主干')
    },
  },
  {
    key: 'text_encoder',
    get label() {
      return tx('文本编码器')
    },
  },
] as const
const text = computed(() => component.value === 'text_encoder')
const kept = computed(() => Object.values(plan.value?.preserved ?? {}).reduce((a, b) => a + b, 0))
const size = computed(() => {
  const p = plan.value
  if (!p) return []
  const max = Math.max(p.input_bytes, p.output_bytes, 1)
  return [
    {
      name: text.value ? tx('原编码器') : tx('原主干'),
      value: p.input_bytes,
      portion: p.input_bytes / max,
    },
    { name: tx('量化副本'), value: p.output_bytes, portion: p.output_bytes / max },
  ]
})
const difference = computed(() => (plan.value ? plan.value.input_bytes - plan.value.output_bytes : 0))
</script>

<template>
  <div class="model-work model-pack">
    <div v-if="editing && item" class="model-split">
      <section class="model-settings">
        <h3>{{ item.name }}</h3>
        <fieldset :disabled="!!busy">
          <template v-if="item.collection">
            <h4>{{ tx('路径组') }}</h4>
            <ParamSelect
              :aria-label="tx('量化路径组')"
              :value="String(index)"
              @change="index = Number(($event.target as HTMLSelectElement).value)"
            >
              <option v-for="(entry, i) in item.collection.entries" :key="i" :value="i">
                {{ entry.name }}
              </option>
            </ParamSelect>
          </template>
          <template v-if="supportsText">
            <h4>{{ tx('量化组件') }}</h4>
            <ModeButtons
              :title="tx('量化组件')"
              :choices="components"
              :active="component"
              @choose="component = $event"
            />
          </template>
          <h4 id="pack-method">{{ tx('量化方式') }}</h4>
          <p v-if="!choices.length" role="alert">{{ tx('当前引擎没有可用的量化方式。') }}</p>
          <div class="pack-options" role="radiogroup" aria-labelledby="pack-method">
            <label v-for="option in choices" :key="option.id" :class="{ picked: mode === option.id }">
              <input
                v-model="mode"
                type="radio"
                name="pack-mode"
                :value="option.id"
                :aria-label="option.name"
              />
              <span>
                <b>{{ option.name }}</b>
                <small>{{ option.note }}</small>
              </span>
            </label>
          </div>
          <h4>{{ tx('副本保存位置') }}</h4>
          <p v-if="!folder" class="model-local">
            <HardDrive :size="15" />
            {{ tx('默认存入项目 models 目录') }}
          </p>
          <PathPicker
            field="model.root"
            :control-label="tx('量化副本目录')"
            :value="folder"
            @change="folder = String($event ?? '')"
          />
        </fieldset>
      </section>
      <section class="model-results" :aria-busy="checking">
        <h3>{{ tx('副本预览') }}</h3>
        <p v-if="checking" role="status">
          {{ tx('正在读取{0}文件头…', text ? tx('文本编码器') : tx('主干')) }}
        </p>
        <p v-else-if="previewError" role="alert">{{ previewError }}</p>
        <template v-else-if="plan">
          <div class="pack-format">
            <b>{{ Object.keys(plan.source).join(' + ') }}</b>
            <ArrowRight :size="17" />
            <b>{{ plan.precision }}</b>
            <span>{{ tx('{0} 个投影 · {1} 个源文件', plan.count, plan.shards) }}</span>
          </div>
          <p v-if="text && plan.base === 'anima' && plan.protected?.length">
            {{
              tx('文本编码器最后一层的 {0} 个前馈投影保留原精度，减少提示词偏差。', plan.protected.length)
            }}
          </p>
          <p v-else-if="text && kept">{{ tx('另有 {0} 个投影保留原精度。', kept) }}</p>
          <p v-if="text && plan.base === 'anima'" class="pack-caution">
            <template v-if="mode === 'w6a8'">
              {{
                tx(
                  '六位量化仍会改变提示词特征。若只需节省训练阶段显存，建议保留原始文本编码器，优先压缩主干。',
                )
              }}
            </template>
            <template v-else>
              {{ tx('Anima 的文本编码器较小，量化仍可能明显改变文本特征。空间足够时建议保留原始编码器。') }}
            </template>
          </p>
          <figure :aria-label="text ? tx('文本编码器文件大小对比') : tx('主干文件大小对比')">
            <div v-for="row in size" :key="row.name" class="size-row">
              <span>{{ row.name }}</span>
              <div><i :style="{ transform: 'scaleX(' + row.portion + ')' }" /></div>
              <strong>{{ bytes(row.value) }}</strong>
            </div>
            <figcaption v-if="difference > 0">
              {{
                tx(
                  '{0}文件减小 {1}，约 {2}%',
                  text ? tx('文本编码器') : tx('主干'),
                  bytes(difference),
                  Math.round((100 * difference) / plan.input_bytes),
                )
              }}
            </figcaption>
            <figcaption v-else>{{ tx('此底模较小，保存副本不会节省空间。') }}</figcaption>
          </figure>
          <h4>{{ tx('模型库名称') }}</h4>
          <p>{{ plan.name }}</p>
          <h4>{{ tx('新文件') }}</h4>
          <p class="pack-path">{{ plan.path }}</p>
          <p v-if="plan.exists" role="alert">
            {{ tx('已有同名副本。可以直接使用已有文件，或更换保存目录。') }}
          </p>
          <p v-else-if="!plan.sufficient" role="alert">{{ tx('磁盘空间不足，请更换保存目录。') }}</p>
          <p v-else>
            {{ tx('需要另存 {0}，磁盘可用 {1}。', bytes(plan.output_bytes), bytes(plan.free_bytes)) }}
          </p>
        </template>
        <div class="pack-help">
          <Cpu :size="18" />
          <div>
            <h4>{{ tx('本机 CPU 转换期间无法提交训练') }}</h4>
            <p v-if="mode === 'nvfp4'">
              {{ tx('选「原生」存储和「BF16 加速」即可，不需要开启 NVFP4 反向。') }}
            </p>
            <p v-else-if="mode === 'w6a8' && !text">
              {{
                tx(
                  '选「原生」存储和「BF16 加速」。每 256 列旋转，每 16 列独立选择比例。与 INT8 加速和高值通道分离互斥。',
                )
              }}
            </p>
            <template v-if="text">
              <p>
                {{
                  tx(
                    '仅另存文本编码器。保留词嵌入、归一化和卷积精度，略过视觉塔和输出头。主干与原工作流不变。',
                  )
                }}
              </p>
              <p>{{ tx('文本特征可能改变，首次使用需重新缓存。只想节省训练阶段显存时优先压缩主干。') }}</p>
            </template>
            <p v-else>{{ tx('转换有精度损失。只另存主干，保留原底模、工作流和其他组件路径。') }}</p>
            <p>{{ tx('可以切换页面。退出服务会取消未完成的转换。') }}</p>
          </div>
        </div>
      </section>
    </div>
    <section v-else-if="progress" class="model-progress">
      <h3>{{ progress.name }}</h3>
      <div class="model-row">
        <strong role="status">{{ phases[progress.phase ?? 'starting'] }}</strong>
        <b>{{ percent.toFixed(1) }}%</b>
      </div>
      <div
        class="model-meter"
        role="progressbar"
        :aria-label="tx('量化进度')"
        :aria-valuenow="Math.round(percent)"
      >
        <i :style="{ transform: 'scaleX(' + percent / 100 + ')' }" />
      </div>
      <div class="model-row">
        <span>{{ bytes(progress.done || 0) }} / {{ bytes(progress.total || 0) }}</span>
        <span>{{ tx('已处理 {0} 个矩阵', progress.matrices || 0) }}</span>
      </div>
      <p v-if="running">{{ tx('可返回模型库查看进度。退出服务会取消未完成的转换。') }}</p>
      <p v-if="progress.error" role="alert">{{ engineMessage(progress.error) }}</p>
      <p v-if="progress.warning" role="alert">{{ engineMessage(progress.warning) }}</p>
      <p v-if="progress.item" class="model-ready">
        <CircleCheck :size="16" />
        {{ tx('已添加到模型库 · {0}', progress.item.name) }}
      </p>
      <p v-if="progress.status === 'complete'" class="model-local">
        <FolderOpen :size="16" />
        {{ progress.path }}
      </p>
      <details v-if="progress.relative_rmse !== undefined">
        <summary>{{ tx('权重抽样误差') }}</summary>
        <p>
          {{
            tx(
              '相对均方根误差 {0}%，抽样 {1} 个权重值。只衡量量化的数值变化，无法据此判断训练或出图效果。',
              (100 * progress.relative_rmse).toFixed(3),
              progress.samples?.toLocaleString(),
            )
          }}
        </p>
      </details>
    </section>
    <p v-else-if="!disconnected" role="status" class="model-progress">{{ tx('正在检查量化任务…') }}</p>
    <footer class="model-bottom">
      <p v-if="error" role="alert">{{ error }}</p>
      <p v-else-if="busy" role="status">{{ busy }}</p>
      <button v-if="disconnected" class="outline" @click="refresh()">
        <RefreshCw :size="15" />
        {{ tx('刷新状态') }}
      </button>
      <template v-else-if="editing && item">
        <button v-if="previewError" class="outline" @click="edit">
          <RefreshCw :size="15" />
          {{ tx('重新核对') }}
        </button>
        <button class="primary" :disabled="!allowed" @click="start">
          <Shrink :size="16" />
          {{ tx('开始量化') }}
        </button>
      </template>
      <button
        v-else-if="running"
        class="outline"
        :disabled="!!busy || ['canceling', 'saving'].includes(progress?.phase || '')"
        @click="cancel"
      >
        <X :size="16" />
        {{ tx('取消量化') }}
      </button>
      <template v-else-if="progress">
        <button v-if="item" class="outline" @click="edit">{{ tx('重新选择') }}</button>
        <button
          v-if="progress.item"
          class="primary"
          @click="emit('done', tx('量化副本已保存'), progress.item.id)"
        >
          {{ tx('查看副本') }}
          <ArrowRight :size="16" />
        </button>
      </template>
    </footer>
  </div>
</template>

<style scoped>
.pack-options {
  display: grid;
  gap: 7px;
}
.pack-options label {
  display: grid;
  grid-template-columns: 18px minmax(0, 1fr);
  align-items: start;
  gap: 8px;
  padding: 10px 12px;
  border: 1px solid var(--line);
  border-radius: var(--radius-xs);
  background: var(--surface);
  cursor: pointer;
  transition:
    background-color 140ms,
    border-color 140ms;
}
.pack-options label:hover,
.pack-options label.picked {
  border-color: var(--a);
}
.pack-options .picked {
  background: color-mix(in srgb, var(--a) 6%, var(--surface));
  color: var(--a);
}
.pack-options input {
  accent-color: var(--a);
  margin: 4px 0 0;
}
.pack-options small {
  display: block;
  color: var(--muted);
  font-size: 12px;
  margin-top: 3px;
  line-height: 1.55;
}
.model-results {
  --pack-width: 780px;
}
.model-results > * {
  max-width: var(--pack-width);
}
.model-pack .pack-caution {
  padding: 8px 12px;
  color: var(--warn);
  background: var(--warn-bg);
  border-left: 3px solid var(--warn);
}
.pack-format {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 12px;
  margin-top: 10px;
  font-size: 16px;
}
.pack-format b:last-of-type {
  color: var(--a);
}
.pack-format span {
  font-size: 13px;
  margin-left: auto;
  color: var(--muted);
}
figure {
  display: grid;
  gap: 12px;
  margin: 16px 0 24px;
  padding: 18px 0;
  border-block: 1px solid var(--line);
}
.size-row {
  display: grid;
  grid-template-columns: 5em 1fr 7em;
  align-items: center;
  gap: 10px;
  font-size: 13px;
  font-variant-numeric: tabular-nums;
}
.size-row strong {
  text-align: right;
}
.size-row div {
  height: 12px;
  border-radius: var(--radius-xs);
  background: var(--raised);
  overflow: hidden;
}
.size-row i {
  display: block;
  height: 100%;
  background: var(--a);
  transform-origin: left;
  transition: transform 160ms;
}
.size-row:first-child i {
  background: color-mix(in srgb, var(--muted) 68%, var(--raised));
}
figcaption {
  font-size: 13px;
  color: var(--a);
}
.model-results h4 {
  margin-top: 18px;
}
.pack-path {
  user-select: text;
}
.pack-help {
  display: flex;
  gap: 10px;
  padding-block: 18px;
  margin-top: 22px;
  border-top: 1px solid var(--line);
}
.pack-help svg {
  flex: none;
  color: var(--a);
  margin-top: 2px;
}
.pack-help h4 {
  margin: 0;
}
.model-progress details {
  margin-top: 18px;
  font-size: 13px;
  color: var(--muted);
}
.model-progress summary {
  cursor: pointer;
  color: var(--a);
}
@media (prefers-reduced-motion: reduce) {
  .size-row i,
  .pack-options label {
    transition: none;
  }
}
</style>
