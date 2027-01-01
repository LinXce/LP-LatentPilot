<script setup lang="ts">
import { computed, watch } from 'vue'
import { Check, ChevronDown, Download, FolderOpen, Gauge, HardDrive, Pause, RefreshCw } from '@lucide/vue'
import ParamSelect from '../../ui/ParamSelect.vue'
import PathPicker from '../../ui/PathPicker.vue'
import { bytes } from '../../format'
import { parts, partNames, type ScannedModel } from './access'
import { useDownload, sources, phases } from './download'

const props = defineProps<{ initial?: ScannedModel }>()
const emit = defineEmits<{
  busy: [value: boolean]
  done: [message: string, key?: string]
  follow: [job: string]
}>()
const {
  catalog,
  fallback,
  base,
  input,
  progress,
  plan,
  checking,
  waiting,
  picked,
  previewError,
  editing,
  running,
  stopping,
  allow,
  busy,
  error,
  percent,
  selectBase,
  start,
  pause,
  edit,
  init,
  preview,
} = useDownload(props.initial, (v) => emit('busy', v))
watch(progress, (state) => {
  if (state?.status === 'running' && state.job) emit('follow', state.job)
})
const selected = computed(() =>
  parts.map((part) => ({
    part,
    choice: base.value?.parts[part].find((p) => p.code === input.value.parts[part]),
  })),
)
const planned = computed(() => selected.value.reduce((n, row) => n + (row.choice?.bytes ?? 0), 0))
const status = computed(() =>
  progress.value?.status === 'running'
    ? phases[progress.value.phase ?? 'prepare']
    : progress.value?.status === 'paused'
      ? '已暂停，断点已保留'
      : progress.value?.status === 'complete'
        ? '下载完成'
        : '下载未完成',
)
</script>
<template>
  <div class="model-work">
    <div class="model-split" v-if="base && editing">
      <section class="model-settings">
        <h3>下载来源</h3>
        <fieldset :disabled="!!busy">
          <h4>底模</h4>
          <ParamSelect
            aria-label="下载底模"
            :value="input.base"
            @change="selectBase(($event.target as HTMLSelectElement).value)"
          >
            <option v-for="item in catalog" :key="item.id" :value="item.id">{{ item.name }}</option>
          </ParamSelect>
          <h4>下载源</h4>
          <ParamSelect
            aria-label="下载源"
            :value="input.source"
            @change="input.source = ($event.target as HTMLSelectElement).value"
          >
            <option v-for="(label, id) in sources" :value="id" :key="id">{{ label }}</option>
          </ParamSelect>
          <p v-if="input.source === 'auto'">
            开始下载后，用同一文件的小段测试 Hugging Face、HF 镜像和魔搭。优先用速度快的源，失败时自动换源。
          </p>
          <p v-else>只从所选站点下载，不会自动切换到其他站点。</p>
          <h4>保存位置</h4>
          <p class="model-local" v-if="!input.folder">
            <HardDrive :size="15" />
            {{ fallback }}
          </p>
          <PathPicker
            field="model.root"
            control-label="下载目录"
            :value="input.folder"
            @change="input.folder = String($event ?? '')"
          />
          <p>同一保存位置会复用相同的分件。选择「本地」可以直接使用已有文件。</p>
        </fieldset>
      </section>
      <section class="model-results">
        <div class="model-row">
          <h3>选择分件</h3>
          <strong class="model-amount">{{ bytes(planned) }}</strong>
        </div>
        <p>这里选择磁盘上保存的权重精度。训练计算精度和加载时量化仍由工作流控制。</p>
        <p v-if="base.id === 'anima'" class="model-warning">
          Anima 下载清单提供 BF16 主干。本地 INT8 或 FP8
          可以直接导入，也可以下载后在模型管理中创建量化副本。
        </p>
        <p v-if="base.id === 'krea2'" class="model-warning">
          Krea 2 RAW 需要单独授权。请选择已获授权的本地主模型，也可以跳过它，只下载其他分件。
        </p>
        <fieldset :disabled="!!busy">
          <div v-for="{ part, choice } in selected" :key="part" class="package-part">
            <div class="model-row">
              <h4>{{ partNames[part] }}</h4>
              <span>
                {{
                  choice ? bytes(choice.bytes) : input.parts[part] === 'local' ? '使用已有文件' : '不下载'
                }}
              </span>
            </div>
            <div class="package-choices" role="group" :aria-label="partNames[part]">
              <button
                v-for="item in [
                  ...base.parts[part],
                  { code: 'local', label: '本地' },
                  { code: 'skip', label: '跳过' },
                ]"
                :key="item.code"
                :aria-pressed="input.parts[part] === item.code"
                @click="input.parts[part] = item.code"
              >
                <Check v-if="input.parts[part] === item.code" :size="14" />
                {{ item.label }}
              </button>
            </div>
            <PathPicker
              v-if="input.parts[part] === 'local'"
              :field="'model.' + part"
              :control-label="partNames[part]"
              :value="input.local[part]"
              @change="input.local[part] = typeof $event === 'string' ? $event : undefined"
            />
            <small v-if="choice">{{ choice.repositories.join(' · ') }}</small>
          </div>
        </fieldset>
        <details class="model-advanced" v-if="plan">
          <summary>
            <ChevronDown :size="15" />
            文件清单 · {{ plan.files.length }} 项
          </summary>
          <div v-for="file in plan.files" :key="file.path" class="package-file">
            <span>
              {{ partNames[file.part] }} ·
              {{
                file.status === 'selected'
                  ? '本地指定'
                  : file.status === 'local'
                    ? '已有，待校验'
                    : file.status === 'partial'
                      ? '续传 ' + bytes(file.remaining)
                      : bytes(file.bytes)
              }}
            </span>
            <small v-if="file.repository">{{ file.repository }} / {{ file.filename }}</small>
            <small>{{ file.path }}</small>
          </div>
        </details>
        <p v-if="plan && !plan.complete" class="model-warning">
          已跳过部分分件。这次只保存文件，补齐后可从本地扫描导入。
        </p>
        <p v-else-if="plan">文件校验和模型检查通过后，自动添加到模型库。</p>
      </section>
    </div>
    <section v-else-if="progress && !editing" class="model-progress">
      <h3>{{ progress.name }}</h3>
      <div class="model-row">
        <strong>{{ stopping ? '正在暂停…' : status }}</strong>
        <b>{{ percent.toFixed(1) }}%</b>
      </div>
      <div
        role="progressbar"
        :aria-valuenow="Math.round(percent)"
        aria-label="模型下载进度"
        class="model-meter"
      >
        <i :style="{ transform: 'scaleX(' + percent / 100 + ')' }" />
      </div>
      <div class="model-row">
        <span>{{ bytes(progress.done || 0) }} / {{ bytes(progress.total || 0) }}</span>
        <span v-if="running && progress.source">
          {{ sources[progress.source] }} {{ progress.speed ? bytes(progress.speed) + '/s' : '' }}
        </span>
      </div>
      <p v-if="running">{{ progress.file }} · 可以返回其他页面，下载会继续。</p>
      <p class="model-local">
        <FolderOpen :size="16" />
        {{ progress.folder }}
      </p>
      <p v-if="progress.error" role="alert">{{ progress.error }}</p>
      <p v-if="progress.status === 'complete'" class="model-ready">
        {{
          progress.item
            ? (progress.item.created ? '已添加到模型库 · ' : '已复用模型 · ') + progress.item.name
            : '分件已保存。补齐其余组件后，可通过扫描本地模型导入。'
        }}
      </p>
      <div v-if="progress.rates" class="model-rates">
        <h4>
          <Gauge :size="16" />
          本次测速
        </h4>
        <div v-for="rate in progress.rates" :key="rate.source" class="model-row">
          <span>{{ sources[rate.source] }}</span>
          <span>{{ rate.rate ? bytes(rate.rate) + '/s' : rate.error }}</span>
        </div>
      </div>
    </section>
    <footer class="model-bottom">
      <p v-if="error || previewError" role="alert">{{ error || previewError }}</p>
      <p v-else-if="busy || checking" role="status">{{ busy || '正在检查本地文件…' }}</p>
      <template v-else-if="editing">
        <p v-if="!picked">请至少选择一个需要下载的分件。</p>
        <p v-else-if="waiting.length">
          请指定{{ waiting.map((p) => partNames[p]).join('、') }}或选择跳过。
        </p>
        <p v-else-if="plan?.offline && !allow" class="model-warn-text">
          环境处于离线模式，可改用本地文件。
        </p>
        <p v-else-if="plan" role="status">
          <strong>还需下载 {{ bytes(plan.remaining) }}</strong>
          　可用 {{ bytes(plan.free) }}
          <span class="model-warn-text" v-if="plan.free < plan.remaining">· 磁盘空间不足</span>
        </p>
      </template>
      <div class="grow" v-else />
      <button class="outline" v-if="!base && !busy" @click="init">重试</button>
      <button v-if="editing && previewError" class="outline" @click="preview">重新检查</button>
      <button v-if="editing && base" class="primary" :disabled="!allow || !!busy" @click="start">
        <Download :size="16" />
        {{ plan?.remaining === 0 ? '校验本地文件' : '开始下载' }}
      </button>
      <button v-else-if="running" class="outline" :disabled="stopping" @click="pause">
        <Pause :size="16" />
        暂停下载
      </button>
      <template v-else-if="progress">
        <button class="outline" @click="edit">
          <RefreshCw :size="15" />
          {{ progress.status === 'complete' ? '继续选择分件' : '检查并续传' }}
        </button>
        <button
          v-if="progress.status === 'complete'"
          class="primary"
          @click="emit('done', progress.item ? '权重已通过检查' : '文件已保存', progress.item?.id)"
        >
          返回查看
        </button>
      </template>
    </footer>
  </div>
</template>
