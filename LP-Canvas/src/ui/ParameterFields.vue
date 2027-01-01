<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import SliderMode from './SliderMode.vue'
import { textFields, sliderTarget, sliderMode, isTextSlider } from '../flow/slider'
import ParamSelect from './ParamSelect.vue'
import LoraPlus from './LoraPlus.vue'
import { plusKey } from '../flow/adapterMode'
import AdaptiveMode from './AdaptiveMode.vue'
import { checkpointKey, hasCheckpointMode } from '../flow/checkpointMode'
import { canFollowPolicy, followsPolicy } from '../flow/acceleration'
import { computed, nextTick, watch } from 'vue'
import { Cable, CircleHelp, RotateCcw, Star } from '@lucide/vue'
import { isFavorite, toggleFavorite } from '../flow/favoriteFields'
import { snapshot } from '../client'
import { doc, readonly } from '../flow/editor'
import {
  catalogFor,
  commitField,
  editorText,
  fieldInput,
  fieldKeydown,
  rejection,
  setField,
} from '../flow/fields'
import { label, display } from '../flow/labels'
import { parameterSlot, unavailability } from '../flow/parameterRows'
import { modelProfile } from '../flow/layers'
import { selectionValues } from '../flow/groupValues'
import { promote, promotable } from '../flow/promote'
import { isSize, multiKey, stepKey } from '../flow/size'
import type { Block } from '../flow/types'
import type { ParameterRow } from '../flow/parameterRows'
import PathPicker from './PathPicker.vue'
import LayerPicker from './LayerPicker.vue'
import BlockRates from './BlockRates.vue'
import RankControl from './RankControl.vue'
import { isRateTable } from '../flow/blockRates'
import ProjectionPicker from './ProjectionPicker.vue'
import ParameterMode from './ParameterMode.vue'
import IntervalMode from './IntervalMode.vue'
import { intervalSuffix } from '../flow/intervals'
import ParameterInfo from './ParameterInfo.vue'
import StartMode from './StartMode.vue'
import ValidationMode from './ValidationMode.vue'
import { isValidation, roleKey } from '../flow/validationMode'
import { startField } from '../flow/startMode'
import { defaultText, fieldExplanation, parameterHeading } from '../flow/parameterInfo'
import PromptRows from './PromptRows.vue'
import AdjustDataset from '../library/AdjustDataset.vue'
import { durationConflict, epochs, isDuration } from '../flow/duration'
import { isUnit } from '../flow/parameterUnits'
import { warmupConflict, warmupRatio, isWarmup } from '../flow/warmup'
import VramPicker from './VramPicker.vue'
import { budgetKey } from '../flow/vramPresets'
import SizeNote from './SizeNote.vue'
import SizeChoices from './SizeChoices.vue'
const props = withDefaults(
  defineProps<{
    current: Block
    fields: ParameterRow[]
    prefix?: string
    sections?: boolean
  }>(),
  { prefix: '' },
)
const help = defineModel<string>('help', { default: '' })
function slotFor(row: ParameterRow) {
  return row.interval?.steps ?? parameterSlot(row.key)
}
async function toggleHelp(row: ParameterRow, e: MouseEvent) {
  const slot = slotFor(row)
  help.value = help.value === slot ? '' : slot
  if (!help.value) return
  const field = (e.currentTarget as HTMLElement).closest('.field')
  await nextTick()
  field?.scrollIntoView({ block: 'nearest', inline: 'nearest' })
}
watch(
  () => props.current.id,
  () => {
    help.value = ''
  },
)
const layerSpec = computed(() => modelProfile(doc.value, props.current, snapshot.value))
function autoSelect(key: string) {
  return (
    (key === 'runtime.adaptive_cache' && canFollowPolicy(props.current, key, doc.value)) ||
    (key === checkpointKey && hasCheckpointMode(props.current, key, catalogFor(props.current).fields))
  )
}
const isProjection = (key: string) =>
  key.endsWith('.projections') || key === 'runtime.lora_int8_projections'
const layerParams = computed(() => selectionValues(doc.value, props.current, snapshot.value))
const unavailable = computed(() => {
  const n = props.current
  return ['runtime', 'precision'].includes(n.kind)
    ? unavailability(n, catalogFor(n))
    : new Map<string, string[]>()
})
const modeReasons = computed(() => [...new Set([...unavailable.value.values()].flat())].join('。'))
</script>
<template>
  <div
    v-for="(o, i) in fields"
    :key="slotFor(o)"
    class="setting-cell"
    :class="{
      'long-setting':
        o.f.type === 'list' ||
        o.f.path ||
        isUnit(o.key) ||
        !!o.interval ||
        isValidation(o.key) ||
        o.key === budgetKey ||
        ['model.search_dirs', 'data.fixed_caption', 'sample.negative_prompt'].includes(o.key),
    }"
  >
    <div v-if="sections && !i && o.order !== 99" class="section-name">{{ tx('常用设置') }}</div>
    <VramPicker v-if="current.kind === 'runtime' && o.key === budgetKey" :node="current" />
    <div
      :id="prefix + 'field-' + o.key"
      :data-parameter="o.key"
      :class="[
        'field',
        {
          blocked: !o.allowed,
          boolean: o.f.type === 'bool' && o.key !== roleKey && !autoSelect(o.key),
        },
      ]"
    >
      <div
        class="field-head"
        @contextmenu="
          (e) => {
            if (sections && !readonly && o.allowed && promotable(current, o.key, o.f)) {
              e.preventDefault()
              promote(current, o.key, o.f)
            }
          }
        "
      >
        <label
          :for="
            o.f.choices.length ||
            o.f.type === 'bool' ||
            o.key === plusKey ||
            (isProjection(o.key) && layerSpec)
              ? undefined
              : prefix + 'in-' + o.key
          "
        >
          {{
            o.interval && o.interval.mode !== 'both'
              ? o.interval.title
              : (o.f.editorLabel ?? parameterHeading(o.key))
          }}
        </label>
        <span v-if="o.required" class="mandatory" :title="tx('必填')" aria-hidden="true">*</span>
        <button
          :title="
            tx(
              '{0} · 默认值 {1}\n{2}',
              o.required ? tx('必填') : tx('选填'),
              defaultText(o.key, o.f, o.resetValue, o.placeholder),
              fieldExplanation(o.key, o.f),
            )
          "
          :aria-label="tx('{0} 参数详情', o.f.editorLabel ?? label(o.key))"
          :aria-expanded="help === slotFor(o)"
          :aria-controls="help === slotFor(o) ? prefix + 'info-' + o.key : undefined"
          @click="toggleHelp(o, $event)"
        >
          <CircleHelp :size="14" />
        </button>
        <button
          class="favorite-field"
          :aria-pressed="isFavorite(o.key)"
          :title="isFavorite(o.key) ? tx('取消收藏') : tx('添加到常用参数')"
          :aria-label="tx('{0} 收藏参数', o.f.editorLabel ?? label(o.key))"
          @click="toggleFavorite(o.key)"
        >
          <Star :size="14" :fill="isFavorite(o.key) ? 'currentColor' : 'none'" />
        </button>
        <button
          v-if="sections && promotable(current, o.key, o.f)"
          :disabled="readonly || !o.allowed"
          :aria-label="tx('{0} 转为输入', label(o.key === 'components.adapter' ? 'lora.dora' : o.key))"
          :title="
            o.key === 'components.adapter' ? tx('{0} 转为输入', label('lora.dora')) : tx('转为共享参数输入')
          "
          @click="promote(current, o.key, o.f)"
        >
          <Cable :size="14" />
        </button>
        <button
          v-if="o.modified && !(o.key === roleKey && o.value)"
          class="modified"
          :title="tx('恢复默认')"
          :disabled="readonly"
          @click="setField(current, o.key)"
        >
          <RotateCcw :size="12" />
        </button>
      </div>
      <ParameterInfo v-if="help === slotFor(o)" :id="prefix + 'info-' + o.key" :row="o" :node="current" />
      <p v-if="o.key === 'runtime.low_vram' && o.value && help !== o.key" class="detail">
        {{
          tx(
            '需 CUDA 和梯度重算。逐层换入、卸载激活、分块编码，自动解码使用 CPU。占用更多内存，训练较慢。关闭后恢复原显存设置。',
          )
        }}
      </p>
      <p v-if="o.key === 'runtime.vae_encode_cpu' && o.value && help !== o.key" class="detail">
        {{ tx('图像在 CPU 上编码，首次准备较慢。此选项独立于极低显存模式，不影响文本编码和训练设备。') }}
      </p>
      <p
        v-if="o.key === 'runtime.compute_mode' && modeReasons"
        :class="unavailable.has(String(o.value)) ? 'error' : 'detail'"
      >
        {{ modeReasons }}
      </p>
      <p
        v-else-if="o.key === 'runtime.compute_mode' && o.value !== o.f.default && help !== o.key"
        class="detail"
      >
        <template v-if="o.value === 'fast_int8'">
          {{ tx('已量化的 INT8 底模可保留原始精度，浮点底模需将底模存储精度设为 INT8。') }}
        </template>
        {{ tx('加速训练可能产生数值差异，完整续训需保留此模式。') }}
      </p>
      <p
        v-if="o.key === 'runtime.kernel_mode' && o.value === 'experimental' && help !== o.key"
        class="detail"
      >
        {{ tx('额外融合可能改变浮点求和顺序和训练结果。完整续训请保留此策略，实际启用情况见训练日志。') }}
      </p>
      <p v-if="o.key === 'sample.use_ema' && !o.allowed" class="detail">
        {{ tx('先在训练任务中启用 EMA 窗口。') }}
      </p>
      <p v-if="o.key === 'output.export_ema' && help !== o.key" class="detail">
        {{
          !o.allowed
            ? tx('请先在训练任务中启用 EMA 平滑。')
            : o.value
              ? tx('每次多保存一份 -ema 权重。')
              : tx('只存普通权重，采样和续训不变。')
        }}
      </p>
      <p v-if="!o.allowed && o.modified && o.key !== 'output.export_ema'" class="error">
        {{ tx('与当前模式可能冲突，可点恢复默认移除此项。') }}
      </p>
      <div
        class="control"
        :class="{
          'size-control': isUnit(o.key),
          'size-settings': isSize(o.key),
          'interval-control': !!(o.interval || o.secondInterval),
        }"
      >
        <StartMode v-if="startField(o.key)" :node="current" />
        <IntervalMode v-if="o.interval" :node="current" :interval="o.interval" :disabled="!o.allowed" />
        <ParameterMode v-if="isUnit(o.key)" :name="o.key" :node="current" :disabled="!o.allowed" />
        <SliderMode
          v-if="o.key === sliderMode && current.kind === 'slider'"
          :id="prefix + 'in-' + o.key"
          :node="current"
          :disabled="!o.allowed"
        />
        <LoraPlus
          v-else-if="o.key === plusKey"
          :id="prefix + 'in-' + o.key"
          :node="current"
          :field="o.f"
          :value="o.value"
          :disabled="readonly || !o.allowed"
        />
        <ValidationMode
          v-else-if="isValidation(o.key)"
          :node="current"
          :name="o.key"
          :control-id="prefix + 'in-' + o.key"
          :value="o.value"
          :disabled="!o.allowed"
          @change="commitField(current, o.key, $event)"
        />
        <AdaptiveMode
          v-else-if="autoSelect(o.key)"
          :node="current"
          :field="o.key"
          :id="prefix + 'in-' + o.key"
          :disabled="readonly || !o.allowed"
          :aria-label="label(o.key)"
        />
        <button
          v-else-if="o.f.type === 'bool'"
          :id="prefix + 'in-' + o.key"
          class="toggle"
          :class="{ on: o.value }"
          role="switch"
          :aria-label="label(o.key)"
          :aria-checked="Boolean(o.value)"
          :disabled="readonly || !o.allowed"
          @click="setField(current, o.key, !o.value)"
        ></button>
        <ParamSelect
          v-else-if="o.f.choices.length"
          :aria-label="o.f.editorLabel ?? label(o.key)"
          :id="prefix + 'in-' + o.key"
          :value="followsPolicy(current, o.key, doc) ? '' : o.value"
          :disabled="readonly || !o.allowed"
          @change="commitField(current, o.key, $event)"
        >
          <option v-if="canFollowPolicy(current, o.key, doc)" value="">{{ tx('跟随策略') }}</option>
          <option v-if="current.kind === 'train_stage' && o.key === 'training.schedule'" value="">
            {{ tx('随优化器') }}
          </option>
          <option
            v-for="v in o.f.choices"
            :key="String(v)"
            :value="v"
            :disabled="o.key === 'runtime.compute_mode' && unavailable.has(String(v))"
          >
            {{ display(v) }}
          </option>
        </ParamSelect>
        <PathPicker
          v-else-if="o.f.path || o.key === 'model.search_dirs'"
          :field="o.key"
          :control-id="prefix + 'in-' + o.key"
          :value="o.value"
          :disabled="readonly || !o.allowed"
          @change="setField(current, o.key, $event)"
        />
        <LayerPicker
          v-else-if="o.key.endsWith('.blocks') && layerSpec"
          :key="current.id + o.key"
          :layout="layerSpec"
          :params="layerParams"
          :ids="o.value as number[]"
          :field="o.key"
          :control-id="prefix + 'in-' + o.key"
          :disabled="readonly || !o.allowed"
          @change="(v) => setField(current, o.key, v)"
        />
        <ProjectionPicker
          v-else-if="isProjection(o.key) && layerSpec"
          :id="prefix + 'in-' + o.key"
          role="group"
          :aria-label="label(o.key)"
          tabindex="-1"
          :projections="layerSpec.targets.all"
          :optional-all="o.key === 'runtime.lora_int8_projections'"
          :values="o.value as string[]"
          :disabled="readonly || !o.allowed"
          @change="(v) => setField(current, o.key, v)"
        />
        <RankControl
          v-else-if="o.key === 'lora.block_ranks'"
          :key="current.id"
          :node="current"
          :disabled="readonly || !o.allowed"
          :control-id="prefix + 'in-' + o.key"
        />
        <BlockRates
          v-else-if="isRateTable(o.key)"
          :id="prefix + 'in-' + o.key"
          :key="current.id + '-' + o.key"
          :depth="layerSpec?.depth ?? 4096"
          :node="current"
          :field="o.key"
          :value="o.value"
          :disabled="readonly || !o.allowed"
        />
        <AdjustDataset
          v-else-if="o.key === 'data.edits'"
          :node="current"
          :params="current.params"
          :disabled="readonly || !o.allowed"
          @change="setField(current, o.key, $event.length ? $event : undefined)"
        />
        <PromptRows
          v-else-if="o.key === 'sample.prompts'"
          :node="current"
          :value="o.value"
          :disabled="readonly || !o.allowed"
          :control-id="prefix + 'in-' + o.key"
        />
        <textarea
          v-else-if="
            (o.f.type === 'list' && o.key !== multiKey) ||
            textFields.includes(o.key) ||
            o.key === sliderTarget
          "
          :id="prefix + 'in-' + o.key"
          rows="3"
          @input="fieldInput($event, current, o.key, o.value)"
          :aria-invalid="rejection(current, o.key) ? true : undefined"
          @keydown="fieldKeydown($event, current, o.key, o.value)"
          :value="Array.isArray(o.value) ? o.value.join('\n') : String(o.value)"
          :disabled="readonly || !o.allowed"
          :placeholder="
            o.key === sliderTarget
              ? isTextSlider(current.params)
                ? tx('例如 a mountain lake')
                : tx('可留空，共用同名 .txt 或空提示词')
              : o.key === 'data.slider_negative'
                ? tx('例如 a mountain lake at noon')
                : o.key === 'data.slider_positive'
                  ? tx('例如 a mountain lake at sunset')
                  : tx('每行一项')
          "
          @change="commitField(current, o.key, $event)"
        ></textarea>
        <span v-else class="field-value">
          <input
            :key="o.key"
            :id="prefix + 'in-' + o.key"
            :value="editorText(o.value, o.key)"
            :aria-label="isUnit(o.key) || o.interval ? label(o.key) : undefined"
            :disabled="readonly || !o.allowed"
            :type="o.f.type === 'str' || o.key === multiKey ? 'text' : 'number'"
            :placeholder="o.placeholder"
            :min="isDuration(o.key) ? 1 : (o.f.minimum ?? undefined)"
            :max="o.f.maximum ?? undefined"
            :step="o.key === stepKey || isSize(o.key) ? o.f.multiple_of || 'any' : 'any'"
            @input="fieldInput($event, current, o.key, o.value)"
            :aria-invalid="rejection(current, o.key) ? true : undefined"
            @keydown="fieldKeydown($event, current, o.key, o.value)"
            @change="commitField(current, o.key, $event)"
          />
          <span v-if="o.interval || o.secondInterval" class="interval-unit">
            {{ intervalSuffix(o.key, o.value) }}
          </span>
        </span>
      </div>
      <p v-if="rejection(current, o.key)" role="alert" class="field-rejection">
        {{ tx('{0}，已保留原值。请修正或按 Esc 还原。', rejection(current, o.key)) }}
      </p>
      <p v-if="o.key === budgetKey && help !== o.key" class="detail">
        {{ tx('0 跟随可用显存。实际峰值可能超过预算。') }}
      </p>
      <p v-if="o.key === checkpointKey && autoSelect(o.key) && help !== o.key" class="detail">
        {{ tx('自动先看能否放下最大微批，放不下再按需重算。预检可查看原因。') }}
      </p>
      <p v-if="o.key === 'runtime.adaptive_cache' && help !== o.key" class="detail">
        {{ tx('CUDA 加速训练时按下一批需求调节重算范围。请将梯度重算设为自动或开启，并关闭激活卸载。') }}
      </p>
      <p v-if="o.key === 'runtime.adaptive_cache_policy' && help !== o.key" class="detail">
        <template v-if="followsPolicy(current, 'runtime.adaptive_cache', doc)">
          {{ tx('预检启用调度后生效。') }}
        </template>
        <template v-if="o.value === 'speed'">
          {{ tx('缩减缓存后每秒图片数至少增加 3% 才保留缩减档。') }}
        </template>
        <template v-else-if="o.value === 'memory'">
          {{ tx('每秒图片数下降不超过 10% 就保留缩减档，单图微批也会尝试。') }}
        </template>
        <template v-else>{{ tx('每秒图片数下降不超过 2% 就保留缩减档。') }}</template>
      </p>
      <p v-if="o.key === 'runtime.kernel_profile' && help !== o.key" class="detail">
        {{ tx('在「训练队列 → 性能」查看前向、反向等耗时。最多计时 32 步，有少量开销。') }}
      </p>
      <p
        v-if="(o.secondInterval || (o.interval && o.interval.mode !== 'both')) && help !== slotFor(o)"
        class="detail"
      >
        {{
          current.kind === 'checkpoint'
            ? tx('−1 跟随权重间隔，0 关闭。正常停止仍会保存最近的更新。')
            : tx('0 关闭该间隔。')
        }}
        <template v-if="o.secondInterval">{{ tx('两种间隔分别生效，重合时只执行一次。') }}</template>
      </p>
      <p v-if="o.key === 'training.checkpoint_at_end'" class="detail">
        {{ tx('最后一步按此开关保存检查点。要从中途恢复，可设置步数、轮次或定时保存。') }}
      </p>
      <p v-if="o.key === 'training.checkpoint_keep' && Number(o.value) > 0" class="detail">
        {{
          tx(
            '保留最近 {0} 个自动检查点。写入并核验下一份后才清理，手动保存、停止、最终状态和权重均保留。',
            o.value,
          )
        }}
      </p>
      <SizeChoices
        v-if="o.key === multiKey || o.key === stepKey"
        :node="current"
        :name="o.key"
        :value="o.value"
        :field="o.f"
        :disabled="readonly || !o.allowed"
      />
      <SizeNote v-else-if="isSize(o.key)" :node="current" :value="Number(o.value)" />
      <p v-if="isWarmup(o.key) && warmupConflict(current.params)" class="error">
        {{ tx('预热步数和比例均已启用，请点选要保留的方式。') }}
      </p>
      <p v-else-if="isWarmup(o.key) && help !== parameterSlot(o.key)" class="detail">
        {{
          tx(
            '{0}0 关闭预热。',
            o.key === warmupRatio ? tx('按总更新步数计算，0.05 表示 5%。') : tx('按优化器更新次数计算。'),
          )
        }}
      </p>
      <p v-if="isDuration(o.key) && durationConflict(current.params)" class="error">
        {{ tx('文件同时设置了步数和轮次，请选择要使用的单位。') }}
      </p>
      <p v-else-if="isDuration(o.key) && help !== parameterSlot(o.key)" class="detail">
        {{
          o.key === epochs
            ? tx('每轮遍历一次训练数据，预检时计算总步数。')
            : tx('每次优化器更新计 1 步，包含续训已完成的步数。')
        }}
      </p>
    </div>
  </div>
</template>
