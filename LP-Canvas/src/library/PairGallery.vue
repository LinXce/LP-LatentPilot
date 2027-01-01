<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, onMounted, onScopeDispose, ref, shallowRef } from 'vue'
import { RefreshCw } from '@lucide/vue'
import { frameTask } from '../frame'
import { api } from '../http'
import { resolved } from '../flow/resources'
import type { Collection } from './collections'
import { message } from './state'
import { sourceOf, type Thumb } from './gallery'

type Pair = { name: string; sides: (number | null)[]; conflict: boolean }
type Result = {
  keys: string[]
  items: Pair[]
  offset: number
  total: number
  pairs: number
  missing: number
  conflicts: number
  skipped: number
}
const props = defineProps<{ group: Collection }>()
const paths = computed(() => props.group.entries.map((e) => String(e.params['data.directory'])))
const data = shallowRef<Result>(),
  query = ref(''),
  issues = ref(false),
  error = ref(''),
  busy = ref(false)
const index = ref(0),
  zoom = ref(1),
  columns = ref<HTMLElement>()
const images = ref<(Thumb | undefined)[]>([])
const pair = computed(() => data.value?.items[index.value])
let scan: AbortController | undefined, decode: AbortController | undefined
function select(i: number) {
  index.value = i
  images.value = []
  center()
  decode?.abort()
  const current = (decode = new AbortController())
  const row = pair.value,
    page = data.value
  if (!row || !page || row.conflict) return
  row.sides.forEach((id, side) => {
    if (id === null) return
    api<Thumb>(sourceOf(page.keys[side], id) + '/thumb', undefined, true, current.signal)
      .then((img) => {
        if (!current.signal.aborted) images.value[side] = img
      })
      .catch((e) => {
        if (!current.signal.aborted) images.value[side] = { error: message(e) }
      })
  })
}
async function load(offset = 0, refresh = false) {
  scan?.abort()
  const current = (scan = new AbortController())
  error.value = ''
  busy.value = true
  const page = data.value
  try {
    const base = '/library/paired'
    if (refresh) {
      query.value = ''
      issues.value = false
    }
    const params = new URLSearchParams({
      offset: String(offset),
      q: query.value,
      issues: String(issues.value),
    })
    const result =
      page && !refresh
        ? await api<Result>(
            base + '/' + page.keys.join('/') + '?' + params,
            undefined,
            true,
            current.signal,
          )
        : await api<Result>(
            base,
            { negative: paths.value[0], positive: paths.value[1] },
            true,
            current.signal,
          )
    if (current.signal.aborted) return
    data.value = result
    select(0)
  } catch (e) {
    if (!current.signal.aborted) error.value = message(e)
  } finally {
    if (!current.signal.aborted) busy.value = false
  }
}
// Keep the pair synchronized without repainting the file list on each move.
const hover = frameTask<{ host: HTMLElement; x: number; y: number }>(({ host, x, y }) => {
  if (zoom.value === 1 || !columns.value) return
  const rect = host.getBoundingClientRect()
  if (!rect.width || !rect.height) return
  const left = ((x - rect.left) / rect.width) * 100
  const top = ((y - rect.top) / rect.height) * 100
  columns.value.style.setProperty('--pair-origin', left + '% ' + top + '%')
})
function pan(e: PointerEvent) {
  if (zoom.value > 1) hover.schedule({ host: e.currentTarget as HTMLElement, x: e.clientX, y: e.clientY })
}
function center() {
  hover.cancel()
  columns.value?.style.removeProperty('--pair-origin')
}
const mismatch = computed(() => {
  const [a, b] = images.value
  return a?.url && b?.url && (a.width !== b.width || a.height !== b.height)
})
onMounted(() => load())
onScopeDispose(() => {
  hover.cancel()
  scan?.abort()
  decode?.abort()
})
</script>

<template>
  <section class="pair-gallery" :aria-label="tx('配对图片预览')">
    <p v-if="group.note">{{ group.note }}</p>
    <p v-if="group.caption">
      <strong>{{ tx('共用文本标签') }}</strong>
      {{ tx('　{0}（只填入空的中性提示词）', group.caption) }}
    </p>
    <div class="pair-bar">
      <strong>{{ tx('{0} 对同名', data?.pairs ?? '…') }}</strong>
      <span v-if="data" :class="{ problem: data.missing || data.conflicts }">
        {{ tx('缺配 {0} · 重名 {1}', data.missing, data.conflicts) }}
      </span>
      <button
        class="outline"
        :title="tx('重新扫描')"
        :aria-label="tx('重新扫描配对图片')"
        :disabled="busy"
        @click="load(0, true)"
      >
        <RefreshCw :size="14" />
      </button>
    </div>
    <p class="error" v-if="error" role="alert">{{ error }}</p>
    <template v-if="data">
      <p class="problem" v-if="data.skipped">{{ tx('{0} 个条目无法读取', data.skipped) }}</p>
      <form class="pair-bar" @submit.prevent="load()">
        <input
          type="search"
          v-model="query"
          maxlength="150"
          :placeholder="tx('搜索相对文件名')"
          :aria-label="tx('搜索配对图片')"
        />
        <button class="outline">{{ tx('查找') }}</button>
        <label>
          <input type="checkbox" v-model="issues" @change="load()" />
          {{ tx('仅缺配和重名') }}
        </label>
      </form>
      <div ref="columns" class="pair-columns">
        <div v-for="(path, i) in paths" :key="i">
          <strong>{{ i ? tx('正向 +1') : tx('负向 −1') }}</strong>
          <div class="folder" :title="resolved(path)">{{ resolved(path) }}</div>
          <div class="photo" @pointermove="pan" @pointerleave="center">
            <span v-if="!pair">{{ tx('无匹配结果') }}</span>
            <span v-else-if="pair.conflict">{{ tx('同名冲突') }}</span>
            <span v-else-if="pair.sides[i] == null">{{ tx('此侧缺图') }}</span>
            <img
              v-else-if="images[i]?.url"
              :alt="pair.name + (i ? tx(' 正向') : tx(' 负向'))"
              :src="
                zoom > 1 ? '/api/v1' + sourceOf(data.keys[i], pair.sides[i]!) + '/large' : images[i]?.url
              "
              @error="images[i] = { error: tx('无法读取预览，请刷新配对图片') }"
              :style="{ transform: 'scale(' + zoom + ')' }"
            />
            <span v-else>{{ images[i]?.error || tx('加载中…') }}</span>
          </div>
          <small v-if="images[i]?.url">{{ images[i]?.width }} × {{ images[i]?.height }}</small>
        </div>
      </div>
      <p v-if="mismatch" class="problem">{{ tx('两端原图尺寸不一致，请先对齐。') }}</p>
      <div class="pair-bar" v-if="pair">
        <strong>{{ pair.name }}</strong>
        <label>
          {{ tx('同步放大') }}
          <input v-model.number="zoom" type="range" min="1" max="4" step=".25" />
          {{ zoom }}×
        </label>
      </div>
      <div class="pair-list">
        <button v-for="(p, i) in data.items" :key="p.name" :aria-pressed="index === i" @click="select(i)">
          {{ p.name }}{{ p.conflict ? tx(' · 重名') : p.sides.includes(null) ? tx(' · 缺配') : '' }}
        </button>
      </div>
      <div class="pair-bar" v-if="data.total > 12">
        <button class="outline" :disabled="busy || !data.offset" @click="load(data.offset - 12)">
          {{ tx('上一页') }}
        </button>
        <span>{{ data.offset + 1 }}–{{ data.offset + data.items.length }} / {{ data.total }}</span>
        <button
          class="outline"
          :disabled="busy || data.offset + 12 >= data.total"
          @click="load(data.offset + 12)"
        >
          {{ tx('下一页') }}
        </button>
      </div>
      <small>{{ tx('同名统计仅检查文件名。预检还会检查全部配对的尺寸、内容和标签。') }}</small>
    </template>
  </section>
</template>
<style scoped>
.pair-gallery {
  display: grid;
  gap: 12px;
  font-size: 13px;
  min-width: 0;
  grid-template-columns: minmax(0, 1fr);
}
.pair-gallery p {
  margin: 0;
  overflow-wrap: anywhere;
}
.pair-bar,
.pair-list,
.pair-bar label {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.pair-bar > strong {
  margin-right: auto;
  overflow-wrap: anywhere;
}
.pair-bar input[type='search'] {
  min-width: 120px;
  flex: 1;
}
.pair-bar input[type='range'] {
  width: 100px;
}
.pair-columns {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
}
.folder {
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  margin: 5px 0;
  direction: rtl;
  text-align: left;
}
.folder,
small,
.photo {
  color: var(--muted);
}
.photo {
  display: grid;
  place-items: center;
  height: clamp(150px, min(30vh, calc(100vh - 680px)), 420px);
  min-width: 0;
  overflow: hidden;
  background: var(--raised);
  border: 1px solid var(--line);
  position: relative;
  overflow-wrap: anywhere;
}
.photo img {
  position: absolute;
  transform-origin: var(--pair-origin, 50% 50%);
  width: 100%;
  height: 100%;
  object-fit: contain;
  pointer-events: none;
}
.pair-list button {
  max-width: 100%;
  white-space: normal;
  overflow-wrap: anywhere;
  border: 1px solid var(--line);
  padding: 6px 10px;
}
.pair-list button[aria-pressed='true'] {
  color: var(--a);
  border-color: var(--a);
}
.problem {
  color: var(--warn);
}
</style>
