<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref, watch } from 'vue'
import {
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  ImageOff,
  Images,
  RefreshCw,
  Search,
  ZoomIn,
} from '@lucide/vue'
import { resolved } from '../flow/resources'
import type { Params } from '../flow/types'
import { snapshot } from '../client'
import { filters, issues, useGallery, useThumbnails, sourceOf } from './gallery'
import AdjustImage from './AdjustImage.vue'
import AdjustLabels from './AdjustLabels.vue'
import { editsOf, type DatasetEdit } from '../flow/datasetEdits'
import QualityCheck from './QualityCheck.vue'
import GalleryCaption from './GalleryCaption.vue'
import GalleryViewer from './GalleryViewer.vue'
import './gallery.css'

const props = defineProps<{ params?: Params; draft?: DatasetEdit[]; defaults?: Record<string, unknown> }>()
const emit = defineEmits<{ change: [edits: DatasetEdit[]] }>()
const changes = computed(() => props.draft ?? editsOf(props.params ?? {}))
const adjusted = computed(
  () =>
    new Map(
      changes.value.flatMap((v) =>
        'image' in v ? [[v.image.toLowerCase(), Boolean(v.exclude)] as const] : [],
      ),
    ),
)
const {
  page,
  current,
  position,
  index,
  query,
  state,
  busy,
  error,
  viewer,
  refresh,
  filter,
  flip,
  step,
  checked,
} = useGallery(() => props.params)
const grid = ref<HTMLElement>()
const detail = ref<HTMLElement>()
const thumbs = useThumbnails(grid, page, current)
const currentThumb = computed(() => (current.value ? thumbs.get(current.value.id) : undefined))
const folder = computed(() => resolved(String(props.params?.['data.directory'] ?? '')))
const fixed = computed(() => props.params?.['data.caption_format'] === 'fixed')
const visibleFilters = computed(() =>
  (Object.keys(filters) as (keyof typeof filters)[]).filter(
    (key) =>
      key === 'all' ||
      key === state.value ||
      (key === 'conflict' ? page.value?.counts.conflict : fixed.value ? false : key !== 'fixed'),
  ),
)
function clearFilters() {
  if (query.value) {
    state.value = 'all'
    query.value = ''
  } else filter('all')
}
function open(i: number) {
  index.value = i
  viewer.value = true
}
watch(
  () => [page.value?.key, current.value?.id] as const,
  ([key, id], previous) => {
    if (key === previous?.[0] && id === previous[1]) return
    const item = current.value
    if (!item) return
    if (detail.value) detail.value.scrollTop = 0
    const root = grid.value
    const target = root?.querySelector<HTMLElement>('[data-photo="' + item.id + '"]')
    if (!target || !root) return
    const y = target.getBoundingClientRect().top - root.getBoundingClientRect().top
    if (y < 0) root.scrollTop += y
    else if (y + target.offsetHeight > root.clientHeight)
      root.scrollTop += y + target.offsetHeight - root.clientHeight
  },
  { flush: 'post' },
)
</script>

<template>
  <div class="dataset-gallery" :class="{ unbound: !params }">
    <section v-if="params" class="gallery-list" :aria-label="tx('数据集图片')" :aria-busy="busy">
      <div class="gallery-tools">
        <label class="search-field">
          <Search :size="15" />
          <input
            type="search"
            v-model="query"
            :aria-label="tx('搜索图片')"
            :placeholder="tx('搜索图片文件名或子目录')"
            :disabled="!page"
            maxlength="150"
            @keydown.esc="
              !$event.isComposing &&
              query &&
              ($event.preventDefault(), $event.stopPropagation(), (query = ''))
            "
          />
        </label>
        <QualityCheck
          v-if="page && snapshot.capabilities.features.includes('dataset_quality')"
          :key="page.key"
          :page="page"
          :state="state"
          :busy="busy"
          @checked="checked"
          @filter="filter"
        />
        <button
          type="button"
          @click="refresh"
          :aria-label="tx('刷新图片列表')"
          :title="tx('重新读取目录')"
          :disabled="busy && !page"
        >
          <RefreshCw :size="16" />
        </button>
      </div>
      <div class="gallery-folder">
        <span :title="folder" dir="rtl">
          <bdi>{{ folder }}</bdi>
        </span>
        <small>{{ params['data.recursive'] ? tx('包含子目录') : tx('仅当前目录') }}</small>
      </div>
      <div class="gallery-filters" role="group" :aria-label="tx('按标签状态筛选')" v-if="page">
        <button
          type="button"
          v-for="key in visibleFilters"
          :key="key"
          :aria-pressed="state === key"
          @click="filter(key)"
        >
          {{ filters[key] }}
          <span>{{ page.counts[key] }}</span>
        </button>
        <button
          v-if="page.quality"
          type="button"
          :aria-pressed="state === 'review'"
          @click="filter('review')"
        >
          {{ tx('需查看') }}
          <span>{{ page.counts.review }}</span>
        </button>
      </div>
      <p v-if="page?.skipped" class="gallery-warning">
        {{ tx('已跳过 {0} 个无法访问的文件或目录', page.skipped) }}
      </p>
      <div v-if="error" class="gallery-empty" role="alert">
        <AlertTriangle />
        {{ error }}
        <button type="button" class="outline" @click="refresh">{{ tx('重新读取') }}</button>
      </div>
      <div v-else-if="!page || !page.items.length" class="gallery-empty" role="status">
        <Images />
        <span v-if="busy">{{ tx('正在读取图片列表…') }}</span>
        <template v-else-if="query || state !== 'all'">
          <span>{{ tx('没有符合条件的图片') }}</span>
          <button type="button" class="outline" @click="clearFilters">{{ tx('清除筛选') }}</button>
        </template>
        <template v-else>
          <strong>{{ tx('当前目录没有可预览的图片') }}</strong>
          <span>
            {{
              tx(
                '支持 JPG、PNG、WebP、BMP{0}',
                params['data.recursive'] ? '' : tx('，可在数据集设置中开启「包含子目录」'),
              )
            }}
          </span>
        </template>
      </div>
      <div class="gallery-grid" v-else ref="grid">
        <div
          v-for="(photo, i) in page.items"
          :key="photo.id"
          :data-photo="photo.id"
          class="gallery-tile"
          :class="{
            selected: i === index,
            excluded: adjusted.get(photo.name.toLowerCase()),
          }"
        >
          <button
            class="gallery-select"
            type="button"
            :aria-pressed="i === index"
            :aria-label="photo.name"
            :title="photo.name"
            @click="index = i"
            @dblclick="open(i)"
          >
            <span class="gallery-thumb">
              <img
                v-if="thumbs.get(photo.id)?.url"
                :src="thumbs.get(photo.id)?.url"
                alt=""
                draggable="false"
              />
              <ImageOff v-else-if="thumbs.get(photo.id)?.error" />
              <span v-if="adjusted.has(photo.name.toLowerCase())" class="gallery-flag">
                {{ adjusted.get(photo.name.toLowerCase()) ? tx('已排除') : tx('已裁切') }}
              </span>
              <span
                v-else-if="photo.state === 'missing' || photo.state === 'conflict'"
                class="gallery-flag"
              >
                {{ filters[photo.state] }}
              </span>
              <span v-else-if="photo.issues?.length" class="gallery-flag">
                {{ issues[photo.issues[0]] }}
              </span>
            </span>
            <span class="gallery-filename" dir="rtl">
              <bdi>{{ photo.name }}</bdi>
            </span>
            <small v-if="thumbs.get(photo.id)?.url">
              {{ thumbs.get(photo.id)?.width }} × {{ thumbs.get(photo.id)?.height }}
            </small>
            <small v-else>{{ thumbs.get(photo.id)?.error ? tx('无法预览') : '…' }}</small>
          </button>
          <button
            type="button"
            class="gallery-enlarge"
            :aria-label="tx('查看大图 {0}', photo.name)"
            :title="tx('查看大图')"
            @click="open(i)"
          >
            <ZoomIn :size="16" />
          </button>
        </div>
      </div>
      <div v-if="page && page.total > page.limit" class="gallery-pager">
        <span>{{ tx('共 {0} 张', page.total) }}</span>
        <button
          type="button"
          :aria-label="tx('图片上一页')"
          :disabled="!page.offset || busy"
          @click="flip(-1)"
        >
          <ChevronLeft :size="16" />
        </button>
        <span>
          {{ Math.floor(page.offset / page.limit) + 1 }} / {{ Math.ceil(page.total / page.limit) }}
        </span>
        <button
          type="button"
          :aria-label="tx('图片下一页')"
          :disabled="page.offset + page.limit >= page.total || busy"
          @click="flip(1)"
        >
          <ChevronRight :size="16" />
        </button>
      </div>
    </section>
    <aside class="gallery-detail" ref="detail" :aria-label="tx('图片详情')">
      <template v-if="params && page && current && !error">
        <div class="gallery-file">
          <strong>{{ current.name }}</strong>
          <span v-if="currentThumb?.url" class="gallery-dimensions">
            {{ currentThumb.width }} × {{ currentThumb.height }}
          </span>
        </div>
        <AdjustImage
          v-if="draft"
          :edits="draft"
          :defaults="defaults"
          :name="current.name"
          :image="currentThumb?.url"
          :source="sourceOf(page.key, current.id)"
          @change="emit('change', $event)"
        />
        <button
          v-else
          class="gallery-cover"
          type="button"
          :aria-label="tx('放大所选图片')"
          @click="viewer = true"
          :disabled="!currentThumb?.url"
        >
          <template v-if="currentThumb?.url">
            <img :src="currentThumb.url" :alt="current.name" />
            <ZoomIn :size="16" />
          </template>
          <span v-else-if="currentThumb?.error" class="gallery-warning">{{ currentThumb.error }}</span>
          <Images v-else :size="22" />
        </button>
        <div class="gallery-warning quality-notes" v-if="current.issues?.length">
          <div v-if="current.issues.includes('unreadable')">
            {{ tx('图片无法读取或超出预览限制，请检查源文件。') }}
          </div>
          <div v-if="current.issues.includes('bad_caption')">
            {{ tx('标签文件无法读取、为空或格式异常。') }}
          </div>
          <div v-if="current.peer">
            {{ tx('共 {0} 张文件内容相同，另一张是 {1}', current.peer.count, current.peer.name) }}
          </div>
          <div v-if="current.issues.includes('small')">{{ tx('短边小于 512 像素，请核对细节。') }}</div>
          <div v-if="current.issues.includes('wide')">
            {{ tx('长边超过短边的 3 倍，请留意训练裁剪。') }}
          </div>
        </div>
        <AdjustLabels
          v-if="draft"
          :edits="draft"
          :layout="params['data.caption_format'] === 'layout_json'"
          @change="emit('change', $event)"
        />
        <GalleryCaption :photo="current" :gallery="page.key" :params="params" :edits="changes" />
        <GalleryViewer
          v-if="viewer"
          :photo="current"
          :gallery="page.key"
          :thumb="currentThumb"
          :position="position"
          :total="page.total"
          :busy="busy"
          @step="step"
          @close="viewer = false"
        />
      </template>
      <p v-else-if="params && !$slots.default" role="status">
        {{ busy ? tx('正在读取…') : tx('选择图片查看文本标签') }}
      </p>
      <details v-if="page?.quality" class="gallery-summary">
        <summary>{{ tx('整个目录的检查统计') }}</summary>
        <div
          v-for="(size, i) in [tx('短边小于 512'), tx('短边 512–1023'), tx('短边 1024 及以上')]"
          :key="i"
        >
          <span>{{ size }}</span>
          <span>{{ tx('{0} 张', page.quality.sizes[i]) }}</span>
        </div>
        <strong v-if="page.quality.tags.length">{{ tx('常见标签') }}</strong>
        <div v-for="[word, count] in page.quality.tags" :key="word">
          <span>{{ word }}</span>
          <span>{{ tx('{0} 张', count) }}</span>
        </div>
        <small v-if="page.quality.limited">{{ tx('部分超长标签或超出统计上限的词未计入。') }}</small>
        <small>{{ tx('仅统计可读图片的尺寸。检查提示供参考，不会修改或排除素材。') }}</small>
      </details>
      <slot />
    </aside>
  </div>
</template>
