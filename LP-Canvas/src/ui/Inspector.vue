<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import KeyHint from './KeyHint.vue'
import BundleInspector from './BundleInspector.vue'
import { selectedBundle } from '../flow/presetActions'
import PixelGlyph from './PixelGlyph.vue'

import { classic } from '../theme'
import { specs, online } from '../client'
import { current, doc, copy, paste, patch, remove, readonly } from '../flow/editor'
import {
  Search,
  PanelRightClose,
  Maximize2,
  Trash2,
  Copy,
  ChevronDown,
  ScanSearch,
  Star,
  SlidersHorizontal,
  X,
} from '@lucide/vue'
import InspectorContext from './InspectorContext.vue'
import InspectorReset from './InspectorReset.vue'
import { useInspectorFields } from './useInspectorFields'
import ParameterFields from './ParameterFields.vue'
import FavoriteFields from './FavoriteFields.vue'
import { canPreview, preflight } from '../flow/preflight'
import { icons, color } from '../flow/visual'
import { focusSetting } from './setup'
import { trackDraftInput } from '../flow/draftInput'
defineEmits<{ expand: []; collapse: [event: MouseEvent] }>()

const {
  needle,
  searching,
  showFavorites,
  fieldHelp,
  advanced,
  toggleDetails,
  bound,
  editable,
  fields,
  common,
  extra,
  modifiedCount,
  captionNote,
  warnings,
  clearSearch,
  onSearch,
} = useInspectorFields()
function duplicateSelection() {
  copy()
  paste()
}
</script>
<template>
  <aside class="inspector pane" :aria-label="tx('节点参数')">
    <div class="pane-title">
      <i v-if="classic" class="pixel-tile"><PixelGlyph name="sliders" /></i>
      <SlidersHorizontal v-else class="pane-icon" :size="17" aria-hidden="true" />
      <strong :title="tx('节点参数')">
        <span class="inspector-full">{{ tx('节点参数') }}</span>
        <span class="inspector-short">{{ tx('参数') }}</span>
      </strong>
      <button
        class="favorite-open"
        :title="tx('常用参数')"
        :aria-label="tx('常用参数')"
        :aria-pressed="showFavorites"
        @click="showFavorites = !showFavorites"
      >
        <Star :size="16" :fill="showFavorites ? 'currentColor' : 'none'" />
      </button>
      <button
        class="expand-parameters"
        :title="tx('展开训练面板，集中编辑参数')"
        :aria-label="tx('展开训练面板')"
        @click="$emit('expand')"
      >
        <Maximize2 :size="14" />
        <span class="panel-full">{{ tx('训练面板') }}</span>
        <span class="panel-short" aria-hidden="true">Panel</span>
      </button>
      <button :title="tx('收起参数')" :aria-label="tx('收起参数')" @click="$emit('collapse', $event)">
        <PanelRightClose :size="17" />
      </button>
    </div>
    <FavoriteFields v-if="showFavorites" prefix="fav-side-" />
    <BundleInspector v-else-if="selectedBundle" />
    <template v-else-if="current">
      <div class="identity">
        <i :style="{ '--tint': color(current.kind) }">
          <component :is="icons[current.kind] || icons.unknown" :size="20" />
        </i>
        <input
          :aria-label="tx('重命名节点')"
          @input="trackDraftInput"
          :disabled="readonly"
          :value="current.label || specs[current.kind]?.title || current.kind"
          @change="patch(current.id, { label: ($event.target as HTMLInputElement).value.trim() })"
        />
        <button :title="tx('复制节点')" :disabled="readonly" @click="duplicateSelection">
          <Copy :size="15" />
        </button>
        <button :title="tx('删除选中节点')" :disabled="readonly" @click="remove">
          <Trash2 :size="15" />
        </button>
      </div>
      <p class="tip" v-if="current.version !== specs[current.kind]?.version">
        {{ tx('该节点无法按当前版本解析，原始内容已保留。连接到此节点的任务无法执行。') }}
      </p>

      <div class="filter">
        <Search :size="15" aria-hidden="true" />
        <input
          type="search"
          ref="fieldSearch"
          v-model="needle"
          :placeholder="tx('搜索参数 / 原生字段')"
          :aria-label="tx('搜索参数 / 原生字段')"
          aria-keyshortcuts="Control+f Meta+f"
          @keydown="onSearch"
        />
        <span v-if="searching" role="status">{{ tx('{0} 项', fields.length) }}</span>
        <button
          v-if="needle"
          :aria-label="tx('清空参数搜索')"
          :title="tx('清空参数搜索')"
          @click="clearSearch"
        >
          <X :size="14" />
        </button>
      </div>
      <div ref="fieldList" class="scroll" :key="current.id" :class="{ filtering: searching }">
        <InspectorContext :current="current" />
        <template v-if="searching">
          <ParameterFields
            v-if="fields.length"
            v-model:help="fieldHelp"
            :current="current"
            :fields="fields"
            sections
          />
          <p v-else class="tip">{{ tx('没有匹配的参数') }}</p>
        </template>
        <p v-for="(h, i) in warnings" :key="'warning' + i" class="warning hint">
          {{ h.message }}
          <button v-if="h.field" class="locate-hint" @click="focusSetting(current.id, h.field)">
            <ScanSearch :size="13" />
            {{ tx('定位参数') }}
          </button>
        </p>

        <template v-if="!searching">
          <ParameterFields v-model:help="fieldHelp" :current="current" :fields="common" sections />
          <p v-if="captionNote" class="tip">{{ captionNote }}</p>
          <button
            v-if="extra.length"
            class="optional-parameters outline"
            :aria-label="advanced ? tx('收起更多参数') : tx('展开更多参数')"
            :aria-expanded="advanced"
            @click="toggleDetails"
          >
            <ChevronDown :size="15" />
            {{ tx('{0}详细设置 · {1} 项', advanced ? tx('收起') : tx('展开'), extra.length) }}
            <small v-if="modifiedCount">{{ tx('已修改 {0} 项', modifiedCount) }}</small>
          </button>
          <ParameterFields
            v-if="advanced && extra.length"
            v-model:help="fieldHelp"
            :current="current"
            :fields="extra"
            sections
          />
          <template v-if="['plan_preview', 'statistics'].includes(current.kind)">
            <p class="tip">
              {{
                current.kind === 'statistics'
                  ? tx(
                      '连接「数据集处理」即可统计分辨率与重复文件。接入底模读取本地分词器，接入批次对照每轮分布。',
                    )
                  : tx('接入训练任务的指标端口。预览会核对数据和模型，不下载文件，也不会将训练加入队列。')
              }}
            </p>
            <button
              class="primary"
              :disabled="!online || readonly || !!warnings.length"
              @click="preflight(current.kind, current.id)"
            >
              {{ current.kind === 'statistics' ? tx('统计数据集') : tx('预览训练计划') }}
            </button>
          </template>
          <template v-else-if="current.kind === 'preview'">
            <p class="tip">
              {{
                canPreview
                  ? tx('查看分桶裁剪、水平翻转、蒙版处理和文本标签。仅在点击时读取已绑定的数据集。')
                  : tx('请连接支持数据预览的引擎。')
              }}
            </p>
            <button
              class="primary"
              :disabled="!canPreview || readonly || !!warnings.length"
              @click="preflight('preview', current.id)"
            >
              {{ tx('预览处理结果') }}
            </button>
          </template>
          <p v-else-if="!fields.length" class="tip">
            {{ tx('此节点没有可编辑参数') }}
          </p>
        </template>
      </div>
      <button
        v-if="['model', 'dataset'].includes(current.kind)"
        class="reset inspect-check"
        :disabled="!online || readonly"
        @click="preflight(current.kind, current.id)"
      >
        <ScanSearch :size="14" />
        {{ current.kind === 'model' ? tx('只检查模型') : tx('只检查数据集') }}
      </button>

      <InspectorReset
        v-if="fields.length"
        :key="current.id"
        :current="current"
        :editable="editable"
        :bound="bound"
      />
    </template>
    <div v-else class="inspector-empty">
      <div class="tip">
        {{ tx('选择节点以编辑参数。') }}
        <br />
        {{ tx('双击空白处添加节点。') }}
        <br />
        {{ tx('按住') }}
        <KeyHint keys="Shift" />
        {{ tx('拖动可框选多个节点。') }}
        <br />
        {{ tx('当前工作流有 {0} 个节点。', doc.nodes.length) }}
      </div>
      <img src="/inspector-idle.png" alt="" draggable="false" decoding="async" />
    </div>
  </aside>
</template>
