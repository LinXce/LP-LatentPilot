<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { isAdapter, methodNames } from '../flow/methods.ts'
import { computed, ref, watch } from 'vue'
import { Search, CircleCheck, CircleHelp, TriangleAlert, ChevronLeft, ChevronRight } from '@lucide/vue'
import { bytes } from '../format'
import { modelName, type WeightReport } from './state'
import { precision, needsReview, statusName } from './report'
const props = defineProps<{ report: WeightReport }>()
const source = computed(() => {
  const m = props.report.model
  if (m.basis === 'metadata') return tx('{0} · 文件声明', modelName(m.declared))
  if (m.basis === 'layers') return tx('{0} · 层名推断', modelName(m.inferred))
  if (m.basis === 'family') return tx('{0} · 共用结构', m.candidates.map(modelName).join(' / '))
  return props.report.metadata.base_model || tx('尚未识别')
})
const target = computed(() => {
  const m = props.report.model
  if (m.family_only) return tx('共用结构')
  if (!m.target) return tx('未确定')
  return (
    modelName(m.target) +
    ' · ' +
    { standard: tx('标准结构'), local: tx('本地 DiT'), run: tx('训练记录') }[m.reference]
  )
})
function summarize(items: (number | string)[]) {
  const values = [...new Set(items)]
  return !values.length ? '—' : values.length < 4 ? values.join(' / ') : tx('{0} 种', values.length)
}
const facts = computed(() => {
  const r = props.report,
    rows = r.layers
  return [
    [
      tx('算法'),
      isAdapter(r.adapter)
        ? r.dora
          ? 'DoRA'
          : methodNames[r.adapter]
        : r.adapter === 'mixed'
          ? tx('混合')
          : tx('未识别'),
    ],
    r.adapter === 'boft'
      ? [
          tx('蝶形分块'),
          summarize(rows.map((l) => (l.stages ? tx('块大小 {0} · {1} 级', l.factor, l.stages) : '—'))),
        ]
      : ['Rank', summarize(rows.map((l) => (l.rank === 0 ? tx('完整矩阵') : (l.rank ?? '—'))))],
    [
      r.adapter === 'boft' ? tx('旋转约束') : 'Alpha',
      summarize(rows.map((l) => (l.alpha === null ? tx('未写入') : Number(l.alpha.toPrecision(6))))),
    ],
    [tx('矩阵精度'), summarize(rows.flatMap((l) => l.dtypes.map((k) => precision[k] || k)))],
    [tx('匹配投影'), r.matched + ' / ' + rows.length],
    [tx('ComfyUI 映射'), r.comfy + ' / ' + rows.length],
    ...(r.dora
      ? [
          [
            tx('DoRA 幅度'),
            r.metadata.lp_dora === 'comfy_base'
              ? tx('本机 ComfyUI 兼容')
              : r.metadata.lp_dora === 'direction'
                ? tx('标准格式')
                : tx('文件未声明'),
          ],
        ]
      : []),
  ]
})
const query = ref(''),
  issues = ref(false),
  offset = ref(0)
const pageSize = 50
const filtered = computed(() => {
  const q = query.value.trim().toLowerCase()
  return props.report.layers.filter(
    (l) =>
      (!issues.value || needsReview(l)) &&
      (!q || [l.name, l.prefix, l.issues.join(' ')].some((s) => s?.toLowerCase().includes(q))),
  )
})
const shown = computed(() => filtered.value.slice(offset.value, offset.value + pageSize))
const table = ref<HTMLElement>()
watch([issues, query], () => (offset.value = 0))
watch([issues, query, offset], () => table.value?.scrollTo(0, 0))
const size = (shape?: number[]) => shape?.map((n) => n || '?').join(' × ') || '—'
</script>
<template>
  <section class="weight-report" :data-status="report.status">
    <div class="result-title">
      <strong :class="report.status">
        <component
          :is="
            report.status === 'match'
              ? CircleCheck
              : report.status === 'unknown'
                ? CircleHelp
                : TriangleAlert
          "
          :size="17"
        />
        {{ statusName[report.status] }}
      </strong>
      <span>{{ tx('{0} · {1} 个张量', bytes(report.bytes), report.tensors) }}</span>
    </div>
    <div class="model-id">
      <span>{{ tx('来源') }}</span>
      <b>{{ source }}</b>
      <span>{{ tx('对照') }}</span>
      <b>{{ target }}</b>
    </div>
    <dl class="facts-grid">
      <div v-for="[name, value] in facts" :key="name">
        <dt>{{ name }}</dt>
        <dd>{{ value }}</dd>
      </div>
    </dl>
    <div class="report-notes">
      <p v-if="report.initialization" :class="{ problem: !report.initialization.compatible }">
        {{
          tx(
            '按原参数初始化 · {0}',
            report.initialization.compatible ? tx('通过') : report.initialization.detail,
          )
        }}
      </p>
      <p v-for="error in report.errors" :key="error" class="problem">{{ error }}</p>
      <p v-for="note in report.notes" :key="note" class="note">{{ note }}</p>
      <p>{{ tx('ComfyUI 按层名和矩阵尺寸静态核对。实际加载还取决于本机 ComfyUI 版本、底模与加载器。') }}</p>
    </div>
    <template v-if="report.layers.length">
      <div class="layer-tools">
        <label class="search search-field">
          <Search :size="15" />
          <input v-model="query" :placeholder="tx('搜索层名或原始前缀')" :aria-label="tx('搜索权重层')" />
        </label>
        <label class="issues">
          <input type="checkbox" v-model="issues" />
          {{ tx('仅看待核对') }}
        </label>
        <span>{{ tx('{0} 层', filtered.length) }}</span>
      </div>
      <div ref="table" class="layer-scroll">
        <table>
          <thead>
            <tr>
              <th>{{ tx('原始投影名') }}</th>
              <th>{{ tx('输入 × 输出') }}</th>
              <th>{{ report.adapter === 'boft' ? tx('蝶形分块与约束') : 'Rank / Alpha' }}</th>
              <th>{{ tx('精度') }}</th>
              <th>{{ tx('核对结果') }}</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="r in shown" :key="r.prefix">
              <td>
                <code>{{ r.prefix }}</code>
                <small v-if="r.name && r.name !== r.prefix">{{ tx('对应 {0}', r.name) }}</small>
              </td>
              <td>
                {{ size(r.shape) }}
                <small v-if="r.expected && size(r.expected) !== size(r.shape)">
                  {{ tx('需要 {0}', size(r.expected)) }}
                </small>
              </td>
              <td>
                <template v-if="r.adapter === 'boft'">
                  {{ r.stages ? tx('块大小 {0} · {1} 级', r.factor, r.stages) : '—' }}
                  <small>{{ r.alpha ? tx('旋转约束 {0}', r.alpha) : tx('无旋转约束') }}</small>
                </template>
                <template v-else>
                  {{ r.rank === 0 ? tx('完整') : (r.rank ?? '—') }} / {{ r.alpha ?? '—' }}
                  <small v-if="r.factor">{{ tx('因子 {0}', r.factor) }}</small>
                </template>
              </td>
              <td>{{ r.dtypes.map((k) => precision[k] || k).join(' / ') }}</td>
              <td
                :class="{
                  problem: r.issues.length,
                  note: !r.issues.length && needsReview(r),
                }"
              >
                {{
                  r.issues.join(' · ') ||
                  (!r.matched
                    ? tx('未确定')
                    : !r.comfy
                      ? tx('需转换层名')
                      : r.alpha === null
                        ? tx('无 Alpha')
                        : tx('可映射'))
                }}
              </td>
            </tr>
          </tbody>
        </table>
        <p v-if="!filtered.length" class="empty">{{ tx('没有匹配的层。') }}</p>
      </div>
      <div class="layer-page" v-if="filtered.length > pageSize">
        <button :disabled="!offset" :aria-label="tx('上一页投影')" @click="offset -= pageSize">
          <ChevronLeft :size="15" />
        </button>
        {{ offset + 1 }} – {{ offset + shown.length }} / {{ filtered.length }}
        <button
          :disabled="offset + pageSize >= filtered.length"
          :aria-label="tx('下一页投影')"
          @click="offset += pageSize"
        >
          <ChevronRight :size="15" />
        </button>
      </div>
    </template>
    <details v-if="report.unknown_keys.length">
      <summary>
        {{ tx('未支持的张量 · {0} / {1}', report.unknown_keys.length, report.unknown_count) }}
      </summary>
      <code v-for="k in report.unknown_keys" :key="k">{{ k }}</code>
    </details>
    <details>
      <summary>{{ tx('文件与元数据') }}</summary>
      <code>{{ report.filename }}</code>
      <code v-if="report.sha256">SHA-256 · {{ report.sha256 }}</code>
      <code v-for="(value, key) in report.metadata" :key="key">{{ key }} · {{ value }}</code>
    </details>
  </section>
</template>
<style scoped>
.weight-report {
  margin-top: 17px;
  border-top: 1px solid var(--line);
  padding-top: 15px;
  overflow-wrap: anywhere;
  font-variant-numeric: tabular-nums;
  color: var(--fg);
}
.result-title,
.result-title strong,
.layer-tools,
.issues,
.layer-page {
  display: flex;
  align-items: center;
  gap: 7px;
}
.result-title {
  justify-content: space-between;
  flex-wrap: wrap;
}
.result-title strong {
  font-size: 16px;
  color: var(--a);
}
.result-title span,
.model-id span,
.facts-grid dt,
.report-notes,
.layer-tools,
.layer-page,
small {
  color: var(--muted);
  font-size: 12px;
}
.result-title .incompatible,
.problem {
  color: var(--error);
}
.result-title .review,
.result-title .unknown,
.note {
  color: var(--warn);
}
.model-id {
  display: grid;
  grid-template-columns: auto 1fr auto 1fr;
  align-items: baseline;
  gap: 6px 10px;
  margin: 10px 0;
}
.model-id b {
  font-weight: 500;
  font-size: 13px;
}
.facts-grid {
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  background: var(--panel);
  border-radius: var(--radius-menu);
  gap: 16px;
  margin: 16px 0 8px;
  padding: 16px;
  overflow-wrap: anywhere;
}
.facts-grid dd {
  font-size: 15px;
  font-weight: 600;
  margin: 5px 0 0;
}
.report-notes p {
  line-height: 1.6;
  margin: 3px 0;
}
.layer-tools {
  gap: 12px;
  margin: 16px 0 8px;
  flex-wrap: wrap;
}
.search {
  flex: 1;
  min-width: 155px;
}
.issues {
  cursor: pointer;
}
.layer-scroll {
  overflow: auto;
  border-radius: var(--radius);
  max-height: min(30vh, 290px);
  border: 1px solid var(--line);
  overscroll-behavior: contain;
}
.layer-scroll table {
  table-layout: fixed;
  width: 100%;
  min-width: 645px;
  font-size: 12px;
  text-align: left;
  border-spacing: 0;
  border-collapse: separate;
}
th {
  position: sticky;
  top: 0;
  background: var(--raised);
  color: var(--muted);
}
th,
td {
  padding: 8px;
  border-bottom: 1px solid var(--line);
  line-height: 1.4;
}
th:nth-child(1) {
  width: 43%;
}
th:nth-child(2) {
  width: 16%;
}
th:nth-child(4) {
  width: 11%;
}
th:nth-child(5) {
  width: 16%;
}
tbody tr:last-child td {
  border-bottom: 0;
}
tbody tr:hover {
  background: var(--tint-bg);
}
small,
code {
  display: block;
  font-size: 12px;
}
code {
  font-family: var(--mono);
}
.empty,
.layer-page {
  justify-content: center;
  text-align: center;
}
details {
  font-size: 12px;
  margin-top: 10px;
}
summary {
  cursor: pointer;
  color: var(--a);
}
details code {
  margin-top: 6px;
}
@media (max-width: 740px) {
  .facts-grid {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }
  .model-id {
    grid-template-columns: auto 1fr;
  }
}
@media (max-width: 450px) {
  .facts-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
</style>
