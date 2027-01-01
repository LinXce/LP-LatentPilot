<script setup lang="ts">
import { computed, ref } from 'vue'
import { ChevronDown, Clock3, HardDrive } from '@lucide/vue'
import { predict, type Forecast } from '../flow/forecast'
import PhaseMemory from './PhaseMemory.vue'
import { bytes } from '../format'
import { duration } from '../run/protocol'
import { deviceSnapshot, hostConstraint } from './deviceSnapshot'
const props = defineProps<{ value: Forecast; cuda: boolean; deviceBytes?: number }>()
const manual = ref<number>()
const cost = computed(() => predict(props.value, manual.value))
const disk = computed(() => props.value.space)
const low = computed(
  () =>
    disk.value.free_bytes != null &&
    disk.value.total_bytes + (disk.value.reserve_gib ?? 0) * 2 ** 30 > disk.value.free_bytes,
)
const counts = computed(() => props.value.counts)
const timing = computed(() => props.value.timing)
const confidence = computed(() => {
  const v = props.value
  if (cost.value.manual) return '手填参考值'
  if (!v.rate) return '缺少参考速度'
  if (v.source === 'probe') return '短程测速，仅供参考'
  if (v.source !== 'history' || (v.observations ?? 0) < 2) return '依据较少'
  if (v.rate_max && v.rate_min && v.rate_max > 1.25 * v.rate_min) return '速度波动较大'
  return cost.value.missing.length ? '部分阶段缺记录' : '参考较充分'
})
const hardware = computed(() => deviceSnapshot.value)
const hostNotice = computed(() => hostConstraint(hardware.value?.memory))
const finish = computed(() => {
  const seconds = cost.value.seconds
  if (seconds == null || !Number.isFinite(seconds) || seconds > 3.1536e9) return ''
  return new Date((props.value.timestamp + seconds) * 1000).toLocaleString(undefined, {
    month: 'numeric',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  })
})
const readable = (n: number) => (n < 1 ? '不到 1 秒' : duration(n))
const hz = (v: number) => Number(v.toPrecision(4)).toString()
</script>
<template>
  <details class="forecast inset-panel">
    <summary>
      <span>
        <Clock3 :size="14" />
        {{ cost.seconds != null ? (cost.seconds < 1 ? '' : '约 ') + readable(cost.seconds) : '时间待估' }}
        <small>{{ cost.provenance }}</small>
      </span>
      <span :class="{ problem: low }">
        <HardDrive :size="14" />
        输出约 {{ bytes(disk.total_bytes) }} · {{ counts.images }} 张样图
      </span>
      <b>
        估算明细
        <ChevronDown :size="15" class="disclosure-arrow" aria-hidden="true" />
      </b>
    </summary>
    <div class="content">
      <div class="row">
        <strong>
          剩余 {{ counts.remaining }} 步{{
            cost.rate && cost.rate > 0 ? ' · ' + hz(cost.rate) + ' it/s' : ''
          }}
        </strong>
        <span v-if="finish">从预检时开始，约 {{ finish }} 完成</span>
      </div>
      <div v-if="cost.fastest && cost.slowest && cost.slowest - cost.fastest >= 2">
        按历史快慢范围约 {{ readable(cost.fastest) }} 至 {{ readable(cost.slowest) }}。
      </div>
      <div v-if="!value.rate">可先在训练加速中执行「本机测速」再预检，也可输入参考速度。</div>
      <label>
        参考速度
        <input
          type="number"
          min="0"
          step="any"
          placeholder="例如 1"
          v-model.number="manual"
          aria-label="参考速度"
        />
        it/s
        <small>仅用于本次估算</small>
      </label>
      <div class="row" v-if="cost.seconds != null">
        <span v-for="s in cost.segments.filter((t) => t.seconds != null)" :key="s.label">
          {{ s.label }} {{ readable(s.seconds!) }}
        </span>
      </div>
      <small v-if="cost.missing.length">缺少{{ cost.missing.join('、') }}耗时记录，此部分尚未计入。</small>
      <small>时间估算 · {{ confidence }}。不含排队和下载，缓存、设备负载和不同版本都会影响速度。</small>
      <div class="line">
        <strong>
          权重 {{ counts.weights }} 份 · 续训检查点 {{ counts.states }} 份{{
            disk.timed ? ' + 定时' : ''
          }}
          · 样图 {{ counts.images }} 张
        </strong>
        <div class="row">
          <span>权重 {{ bytes(disk.weights_bytes) }}</span>
          <span>检查点 {{ bytes(disk.states_bytes) }}</span>
          <span v-if="disk.cache_bytes != null">任务编码缓存 {{ bytes(disk.cache_bytes) }}</span>
          <span v-if="counts.images">样图 {{ bytes(disk.images_bytes) }}</span>
          <span v-if="disk.free_bytes != null" :class="{ problem: low }">
            输出盘可用 {{ bytes(disk.free_bytes) }}
          </span>
        </div>
        <small v-if="disk.keep">
          保留最近 {{ disk.keep }} 个自动检查点，峰值估计包含先写后清理的空间。手动和停止时另存。
        </small>
        <small v-if="disk.timed">
          定时保存次数取决于实际用时，每个检查点约 {{ bytes(disk.state_bytes ?? 0) }}。{{
            disk.keep ? '按保留上限估计占用。' : '额外的定时保存未计入合计。'
          }}
        </small>
        <small v-if="disk.reserve_gib" :class="{ problem: low }">
          输出盘预留 {{ disk.reserve_gib }} GiB。接近预留值时，训练会尝试保存并停止。
        </small>
        <small v-if="disk.shared_cache_max_bytes">
          跨任务缓存未命中时，缓存目录可能另写约 {{ bytes(disk.shared_cache_max_bytes) }}。
        </small>
        <small v-if="disk.text_unknown">未取得文本长度，未计文本缓存。</small>
        <small v-else-if="disk.text_estimated">部分文本按数据集平均 Token 数估算。</small>
        <small>
          按张量和未压缩图像估算，另留{{
            disk.cache_bytes == null ? '编码缓存、' : ''
          }}文件头、日志和临时文件的空间。
        </small>
      </div>
      <div class="row line" v-if="timing.ram_mib || timing.reserved_mib || (cuda && deviceBytes)">
        <span v-if="cuda && deviceBytes">训练计划显存 {{ bytes(deviceBytes) }}</span>
        <span v-if="cuda && hardware?.gpus.length === 1 && hardware.gpus[0]?.memory">
          显卡容量 {{ bytes(hardware.gpus[0].memory.total) }}
        </span>
        <span v-if="cuda && timing.reserved_mib">
          训练进程参考保留峰值 {{ bytes(timing.reserved_mib * 1048576) }}
        </span>
        <span v-if="timing.ram_mib">历史进程内存峰值 {{ bytes(timing.ram_mib * 1048576) }}</span>
        <span v-if="hardware?.memory">
          系统内存 {{ bytes(hardware.memory.total) }} · 当前可用
          {{ bytes(hardware.memory.total - hardware.memory.used) }}
        </span>
        <span v-if="hostNotice">{{ hostNotice }}</span>
      </div>
      <PhaseMemory
        v-if="cuda && timing.phase_reserved_mib"
        :expected="timing.phase_reserved_mib"
        :source="timing.phase_source"
      />
    </div>
  </details>
  <p v-if="low" class="warning" role="alert">
    {{
      disk.reserve_gib
        ? '预计输出与预留空间之和超过目标盘可用空间，请检查预留值或改选目录。'
        : '预计输出已超过目标盘可用空间，请检查保存频率或改选目录。'
    }}
  </p>
</template>
<style scoped>
.forecast {
  font-size: 13px;
  margin: 8px 0 12px;
  line-height: 1.6;
}
summary,
.row,
label,
summary span {
  display: flex;
  align-items: center;
  gap: 5px 12px;
  flex-wrap: wrap;
}
summary {
  cursor: pointer;
  padding: 8px 12px;
  background: var(--panel);
  border-radius: inherit;
}
details[open] summary {
  border-bottom-left-radius: 0;
  border-bottom-right-radius: 0;
}
summary span {
  gap: 6px;
}
summary b {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  margin-left: auto;
  color: var(--a);
  font-weight: 600;
}
.content {
  padding: 10px 12px;
  border-top: 1px solid var(--line);
  color: var(--fg);
}
.row {
  justify-content: space-between;
}
.line {
  margin-top: 10px;
  padding-top: 9px;
  border-top: 1px solid var(--line);
}
small {
  display: block;
  color: var(--muted);
  font-size: 12px;
}
label {
  margin: 8px 0;
}
.forecast label input[type='number'] {
  width: 8em;
  min-width: 0;
}
.problem {
  color: var(--error);
  font-weight: 600;
}
</style>
