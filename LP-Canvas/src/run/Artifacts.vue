<script setup lang="ts">
import { computed } from 'vue'
import { FileBox, History, Download, RefreshCw } from '@lucide/vue'
import { notify, online } from '../client'
import { creating, derive } from './history'
import { bytes } from '../flow/preflight'
import { data, error, loading, loadAssets, fileUrl } from './assets'
import { target } from './state'
import { finished } from './protocol'
const sections = computed(() => [
  { title: '完整保存点', icon: History, items: data.value?.checkpoints ?? [], state: true },
  { title: '导出权重', icon: FileBox, items: data.value?.exports ?? [], state: false },
])
async function copy() {
  try {
    await navigator.clipboard.writeText(target.value?.directory || '')
    notify('输出目录已复制')
  } catch {
    notify('请手动复制路径')
  }
}
</script>
<template>
  <div class="artifacts scroll" v-if="target">
    <div class="flex-row directory">
      <span>{{ target.directory || '等待分配输出目录' }}</span>
      <button v-if="target.directory" title="复制输出目录" @click="copy">复制路径</button>
      <button :disabled="loading" title="刷新产物" @click="loadAssets"><RefreshCw :size="14" /></button>
    </div>
    <p v-if="error" class="error">{{ error }}</p>
    <p v-if="!finished(target.status)">训练结束或正常停止后核验保存点与权重，采样图可在运行中查看。</p>
    <template v-if="data">
      <p v-for="m in data.issues" :key="m" class="error">{{ m }}</p>
      <p v-for="m in data.warnings" :key="m" class="warning">{{ m }}</p>
      <p v-if="data.metrics?.sample_errors" class="warning">
        采样失败 {{ data.metrics.sample_errors }} 次，请查看日志。
      </p>
      <div v-for="group in sections" :key="group.title" class="artifact-group">
        <h4>
          <component :is="group.icon" :size="15" />
          {{ group.title }} · {{ group.items.length }}
        </h4>
        <div v-for="item in group.items" :key="item.path" class="artifact-item">
          <span>第 {{ item.step }} 步</span>
          <span class="path" :title="item.path">{{ item.path.split('/').at(-1) }}</span>
          <small>
            {{ item.ema ? 'EMA' : item.inspect_only ? '仅查看' : group.state ? '完整状态' : '普通权重' }}
          </small>
          <small v-if="!group.state && item.bytes">{{ bytes(item.bytes) }}</small>
          <small class="digest" :title="item.sha256">{{ item.sha256?.slice(0, 10) }}</small>

          <button
            v-if="item.id && !item.inspect_only"
            :disabled="!online || creating || (group.state && item.step >= target.plan.total_steps)"
            @click="derive(target.id, group.state ? 'state' : 'weights', item.id)"
          >
            {{
              group.state
                ? item.step >= target.plan.total_steps
                  ? '已达目标'
                  : '从此续训'
                : '用此权重初始化'
            }}
          </button>
          <a
            v-if="!group.state && item.id"
            :href="fileUrl(target.id, item)"
            download
            title="下载已校验权重"
          >
            <Download :size="15" />
          </a>
        </div>
      </div>
    </template>
  </div>
</template>
<style scoped>
.artifacts {
  font-size: 13px;
  color: var(--muted);
}
.directory {
  min-width: 0;
  padding-bottom: 4px;
}
.directory span {
  flex: 1;
  overflow-wrap: anywhere;
  user-select: all;
}
.directory button,
.artifacts a {
  color: var(--a);
  font-size: 12px;
}
.artifact-group h4 {
  display: flex;
  align-items: center;
  gap: 7px;
  color: var(--fg);
  margin: 12px 0 3px;
}
.artifact-item {
  border-top: 1px solid var(--line);
  padding: 7px 4px;
  display: flex;
  align-items: center;
  gap: 16px;
}
.artifact-item .path {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  flex: 1;
  color: var(--fg);
}
.artifact-item button {
  font-size: 12px;
  color: var(--a);
  padding: 3px;
}
.artifact-item small {
  font-size: 12px;
}
.digest {
  font-family: Consolas, monospace;
}
@media (max-width: 600px) {
  .digest {
    display: none;
  }
  .artifact-item {
    gap: 8px;
    flex-wrap: wrap;
  }
  .artifact-item .path {
    min-width: 28%;
  }
}
</style>
