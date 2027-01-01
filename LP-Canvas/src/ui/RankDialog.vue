<script setup lang="ts">
import { uiLocale, tx, closeLabel } from '../i18n/core.ts'
import { computed, ref } from 'vue'
import { LockKeyhole, LockKeyholeOpen, RotateCcw } from '@lucide/vue'
import { users } from '../flow/branches'
import { doc } from '../flow/editor'
import {
  allocateRanks,
  currentRanks,
  distributions,
  rankLimits,
  rankTable,
  type RankBudget,
  type RankValues,
  type Distribution,
} from '../flow/rankBudget'
import type { Block } from '../flow/types'
import Modal from './Modal.vue'
import ParamSelect from './ParamSelect.vue'

const props = defineProps<{ plan: RankBudget; disabled: boolean; host: Block }>()
const emit = defineEmits<{ close: []; apply: [ranks: number[]] }>()
const plan = props.plan
const original = currentRanks(plan)
const budget = ref(plan.total)
const mode = ref<Distribution>('parameters')
const pins = ref<RankValues>({})
const automatic = ref(false)
const locked = computed(() => Object.keys(pins.value).length)
const shared = computed(() => users(doc.value, props.host.id).length)
const editable = computed(() => !props.disabled && plan.variable.length > 0)
const fmt = (n: number) => n.toLocaleString(uiLocale())
const minimum = rankLimits(plan, {}).min
const result = computed(() => {
  const draft = { ...original, ...pins.value }
  try {
    if (!Number.isSafeInteger(budget.value) || budget.value <= 0)
      throw Error(tx('请填写正整数的可训练参数总量'))
    const values = automatic.value ? allocateRanks(plan, budget.value, mode.value, pins.value) : draft
    const used = rankLimits(plan, values).min
    const remaining = budget.value - used
    return {
      values,
      used,
      remaining,
      error: remaining < 0 ? tx('已超出预算 {0}，请重新分配或提高预算', fmt(-remaining)) : '',
    }
  } catch (e) {
    return { values: draft, error: (e as Error).message }
  }
})
const rows = computed(() => {
  const values = result.value.values
  const peak = Math.max(
    1,
    ...Object.values(values).filter(Number.isFinite),
    ...plan.layers.flatMap((r) => r.fixedRanks),
  )
  return plan.layers.map((r) => {
    const rank = values[r.id] ?? 0
    const attention = r.names.filter((n) => plan.layout.targets.attention?.includes(n))
    const ffn = r.names.filter((n) => plan.layout.targets.ffn?.includes(n))
    return {
      ...r,
      rank,
      attention,
      ffn,
      changed: !!r.unit && rank !== original[r.id],
      fraction: (100 * Math.max(0, Number.isFinite(rank) ? rank : 0, ...r.fixedRanks)) / peak,
      parameters: r.fixed + r.unit * rank,
    }
  })
})
const changed = computed(() => rows.value.filter((r) => r.changed).length)
const stale = computed(() => JSON.stringify(props.plan) !== JSON.stringify(plan))

function preset(percent: number) {
  budget.value = Math.max(minimum, Math.floor((plan.total * percent) / 100))
  automatic.value = true
}
function distribute(event: Event) {
  mode.value = (event.target as HTMLSelectElement).value as Distribution
  automatic.value = true
}
function reset() {
  pins.value = {}
  budget.value = plan.total
  mode.value = 'parameters'
  automatic.value = false
}
function pin(id: number) {
  if (id in pins.value) delete pins.value[id]
  else pins.value[id] = result.value.values[id]
}
function apply() {
  if (!editable.value || stale.value || result.value.error || !changed.value) return
  emit('apply', rankTable(plan, result.value.values))
}
</script>

<template>
  <Modal :title="tx('分层 Rank 预算')" class="rank-dialog" @close="emit('close')">
    <div class="rank-intro">
      <strong>{{ plan.layout.title }} · {{ plan.dora ? 'DoRA' : 'LoRA' }}</strong>
      <span>{{ tx('已选 {0} / {1} 层', plan.layers.length, plan.layout.depth) }}</span>
      <span>{{ tx('当前 {0} 个参数', fmt(plan.total)) }}</span>
      <span v-if="shared > 1" class="warning">{{ tx('影响 {0} 个训练目标', shared) }}</span>
    </div>
    <div class="budget-fields" v-if="editable">
      <label>
        {{ tx('可训练参数总量') }}
        <input type="number" v-model.number="budget" :min="minimum" step="1" @input="automatic = true" />
      </label>
      <div class="ratios" role="group" :aria-label="tx('按当前参数量设置预算')">
        <button v-for="n in [50, 75, 100]" :key="n" class="outline" @click="preset(n)">{{ n }}%</button>
      </div>
      <label>
        {{ tx('分配方式') }}
        <ParamSelect :value="mode" @change="distribute">
          <option v-for="(name, key) in distributions" :key="key" :value="key">{{ name }}</option>
        </ParamSelect>
      </label>
      <button class="outline" @click="automatic = true">{{ tx('预览分配') }}</button>
    </div>
    <div class="usage" v-if="result.used != null && editable">
      <div class="usage-legend">
        <strong>{{ tx('预计使用 {0}', fmt(result.used)) }}</strong>
        <span v-if="plan.fixed">{{ tx('含固定 {0}', fmt(plan.fixed)) }}</span>
        <span>{{ tx('可用余额 {0}', fmt(result.remaining!)) }}</span>
      </div>
      <div class="rail">
        <i :style="{ width: Math.min(100, (result.used / budget) * 100) + '%' }"></i>
      </div>
    </div>
    <p v-if="stale" class="error" role="alert">{{ tx('工作流已经变化，请关闭并重新查看分配。') }}</p>
    <p v-else-if="result.error" class="error" role="alert">{{ result.error }}</p>
    <p v-else-if="!plan.variable.length">
      {{ tx('所有投影都已在分层训练策略中指定 Rank。清空组内 Rank 后，即可在这里分配。') }}
    </p>
    <p v-else-if="editable" class="rank-explanation">
      {{
        tx(
          '改动某层会锁定它。{0} 分组手填的 Rank 优先，Alpha 保持不变。以预检读取的实际模型尺寸为准。',
          automatic ? tx('其余层随预算重新分配。') : tx('点击「预览分配」可重新分配其余层。'),
        )
      }}
    </p>
    <div class="rank-scroll" tabindex="0" :aria-label="tx('逐层分配预览')">
      <table>
        <thead>
          <tr>
            <th>{{ tx('层号') }}</th>
            <th>{{ tx('训练投影') }}</th>
            <th>{{ tx('原 Rank') }}</th>
            <th>{{ tx('分配 Rank') }}</th>
            <th>{{ tx('参数量') }}</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="r in rows" :key="r.id" :class="{ changed: r.changed }">
            <th scope="row">{{ r.id }}</th>
            <td>
              <span v-if="r.attention.length" class="scope" :title="r.attention.join(' · ')">
                Attn {{ r.attention.length }}
              </span>
              <span v-if="r.ffn.length" class="scope ffn" :title="r.ffn.join(' · ')">
                FFN {{ r.ffn.length }}
              </span>
              <span v-if="!r.attention.length && !r.ffn.length">{{ r.names.join(' · ') }}</span>
              <small v-if="r.fixedRanks.length">{{ tx('分组固定 {0}', r.fixedRanks.join(' / ')) }}</small>
            </td>
            <td>{{ r.unit ? original[r.id] : '—' }}</td>
            <td>
              <div class="rank-row">
                <div class="rail"><i :style="{ width: r.fraction + '%' }"></i></div>
                <template v-if="r.unit && editable">
                  <input
                    type="number"
                    min="1"
                    :max="r.max"
                    step="1"
                    :value="r.rank"
                    :aria-label="tx('第 {0} 层 Rank', r.id)"
                    @input="pins[r.id] = ($event.target as HTMLInputElement).valueAsNumber"
                  />
                  <button
                    :aria-pressed="r.id in pins"
                    :aria-label="tx('锁定第 {0} 层', r.id)"
                    :title="r.id in pins ? tx('取消锁定，跟随分配') : tx('锁定本层 Rank')"
                    @click="pin(r.id)"
                  >
                    <LockKeyhole v-if="r.id in pins" :size="14" />
                    <LockKeyholeOpen v-else :size="14" />
                  </button>
                </template>
                <span v-else>{{ r.unit ? r.rank : tx('分组固定') }}</span>
              </div>
            </td>
            <td>{{ Number.isSafeInteger(r.parameters) && r.parameters > 0 ? fmt(r.parameters) : '—' }}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <template #footer>
      <template v-if="editable">
        <button :title="tx('还原本次预览')" @click="reset">
          <RotateCcw :size="14" />
          {{ tx('还原') }}
        </button>
        <span class="rank-count" aria-live="polite">
          {{ tx('已锁定 {0} 层 · 改动 {1} 层', locked, changed) }}
        </span>
        <div class="grow" />
        <button class="outline" @click="emit('close')">{{ tx('取消') }}</button>
        <button class="primary" :disabled="!!result.error || stale || !changed" @click="apply">
          {{ tx('应用分配') }}
        </button>
      </template>
      <button v-else class="outline" @click="emit('close')">{{ closeLabel() }}</button>
    </template>
  </Modal>
</template>
<style scoped>
.rank-dialog.modal {
  width: min(94vw, 850px);
  font-variant-numeric: tabular-nums;
}
@media (max-height: 740px) {
  .rank-dialog.modal {
    --modal-cap: 96dvh;
  }
  .rank-dialog :deep(.modal-content) {
    padding: 10px 16px 14px;
  }
  .rank-dialog :deep(header),
  .rank-dialog :deep(footer) {
    padding: 8px 16px;
  }
  .rank-dialog .budget-fields {
    margin: 10px 0;
  }
}
.rank-intro,
.usage-legend,
.ratios,
.rank-row {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 5px 16px;
}
.rank-intro,
.usage-legend,
.rank-count {
  color: var(--muted);
  font-size: 13px;
}
.rank-intro strong {
  color: var(--fg);
  font-size: 14px;
}
.budget-fields {
  display: grid;
  grid-template-columns: minmax(148px, 1.3fr) auto minmax(156px, 1fr) auto;
  gap: 12px;
  margin: 18px 0 14px;
  align-items: end;
}
.budget-fields label {
  display: grid;
  gap: 6px;
  font-size: 13px;
}
.budget-fields :is(button, input, select) {
  height: 36px;
  padding: 5px 10px;
}
.budget-fields select {
  width: 100%;
  min-height: 0;
}
.ratios {
  gap: 4px;
}
.usage-legend {
  margin-bottom: 7px;
}
.usage-legend strong {
  color: var(--a);
}
.usage-legend span:last-child {
  margin-left: auto;
}
.rail {
  height: 5px;
  background: var(--raised);
  border-radius: var(--radius-xs);
  overflow: hidden;
}
.rail i {
  display: block;
  height: 100%;
  background: var(--a);
}
.rank-scroll {
  overflow: auto;
  max-height: clamp(190px, 88dvh - 372px, 480px);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
}
table {
  border-spacing: 0;
  width: 100%;
  min-width: 548px;
  font-size: 13px;
}
th,
td {
  height: 40px;
  padding: 4px 10px;
  text-align: left;
  border-bottom: 1px solid var(--line);
}
thead th {
  background: var(--raised);
  position: sticky;
  top: 0;
  z-index: 1;
  color: var(--muted);
  white-space: nowrap;
}
tr > :last-child {
  text-align: right;
}
tbody tr:is(:hover, :focus-within) {
  background: var(--tint-bg);
}
.changed > th {
  color: var(--a);
  box-shadow: inset 3px 0 var(--a);
}
.rank-row {
  gap: 6px;
  flex-wrap: nowrap;
}
.rank-row .rail {
  min-width: 48px;
  flex: 1;
}
.rank-row .rail i {
  background: var(--muted);
}
.changed .rail i {
  background: var(--a);
}
.rank-row input[type='number'] {
  width: 65px;
  padding: 4px 5px;
}
.rank-row input:invalid {
  border-color: var(--error);
}
.rank-row button {
  padding: 5px;
  color: var(--muted);
}
.rank-row button[aria-pressed='true'] {
  color: var(--a);
  background: var(--active);
}
.scope {
  display: inline-block;
  padding: 2px 5px;
  margin-right: 4px;
  color: var(--a);
  background: var(--active);
  font-size: 12px;
  border-radius: var(--radius-xs);
}
.scope.ffn {
  color: var(--success);
  background: color-mix(in srgb, var(--success) 10%, transparent);
}
small {
  display: block;
  color: var(--muted);
}
@media (max-width: 760px) {
  .budget-fields {
    grid-template-columns: minmax(0, 1fr) auto;
    gap: 7px;
  }
  .budget-fields :is(button, input, select) {
    padding: 4px 6px;
  }
  .rank-count {
    font-size: 12px;
  }
}
</style>
