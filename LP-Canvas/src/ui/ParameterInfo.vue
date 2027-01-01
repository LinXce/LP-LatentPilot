<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { defaultText, parameterValue, fieldExplanation, requirementNote } from '../flow/parameterInfo'
import { isDuration } from '../flow/duration'
import { isWarmup } from '../flow/warmup'
import type { ParameterRow } from '../flow/parameterRows'
import type { Block } from '../flow/types'
import { splitKey, validationGroups } from '../flow/validationMode'
import { doc } from '../flow/editor'
import { specs } from '../client'
const props = defineProps<{ row: ParameterRow; node: Block }>()
const text = computed(() => {
  const { key, f, value, resetValue, placeholder } = props.row
  const base = defaultText(key, f, resetValue, placeholder)
  const held =
    key === splitKey && validationGroups(doc.value, props.node, specs.value).some((g) => g.held.length)
  return {
    base,
    current:
      held && !Number(value)
        ? tx('独立目录（未按比例划分）')
        : parameterValue(key, f, value, placeholder ?? tx('未填写')),
    native: placeholder || resetValue !== f.default ? parameterValue(key, f, f.default, tx('无')) : '',
    detail: fieldExplanation(key, f),
    note: requirementNote(key),
  }
})
</script>
<template>
  <div class="detail parameter-info">
    <div class="requirement">
      <strong :class="{ required: row.required }">{{ row.required ? tx('必填') : tx('选填') }}</strong>
      <code>{{ row.key }}</code>
    </div>
    <dl>
      <dt>{{ tx('默认值') }}</dt>
      <dd>{{ text.base }}</dd>
      <template v-if="text.native">
        <dt>{{ tx('引擎默认值') }}</dt>
        <dd>{{ text.native }}{{ row.key === 'training.max_epochs' ? tx('（按步数训练）') : '' }}</dd>
      </template>
      <dt>{{ tx('当前值') }}</dt>
      <dd>{{ text.current }}</dd>
    </dl>
    <div>{{ text.detail }}</div>
    <div v-if="text.note">{{ text.note }}</div>
    <div v-if="isDuration(row.key) || isWarmup(row.key)">
      {{ tx('只提交选中方式的值，切回时恢复上次输入。') }}
    </div>
    <div v-if="!row.allowed">{{ tx('当前设置下此项不可用。') }}</div>
  </div>
</template>
<style scoped>
.parameter-info {
  border-radius: var(--radius);
  user-select: text;
}
.requirement {
  display: flex;
  align-items: baseline;
  flex-wrap: wrap;
  gap: 3px 8px;
}
.requirement strong {
  padding: 2px 6px;
  border-radius: var(--radius-sm);
  font-weight: 600;
  background: var(--surface);
  border: 1px solid var(--border);
}
.required {
  color: var(--a);
}
code {
  min-width: 0;
  font: 12px/1.55 var(--mono);
}
dl {
  display: grid;
  grid-template-columns: auto minmax(0, 1fr);
  column-gap: 16px;
  margin: 6px 0;
}
dd {
  margin: 0;
  color: var(--fg);
  font-weight: 500;
  font-variant-numeric: tabular-nums;
}
</style>
