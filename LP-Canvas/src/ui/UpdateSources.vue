<script setup lang="ts">
import { computed, ref } from 'vue'
import { Check, Copy, ExternalLink } from '@lucide/vue'
import { isDesktop } from '../desktop'
import { installation } from '../http'
import { tx } from '../i18n/core.ts'

const releases = 'https://github.com/LinXce/LP-LatentPilot/releases'
const copied = ref('')
const failed = ref(false)
const git = computed(() => installation.value === 'git')
const commands = ['python tools/source.py check', 'python tools/source.py update']

async function copy(value: string) {
  failed.value = false
  copied.value = ''
  try {
    await navigator.clipboard.writeText(value)
    copied.value = value
  } catch {
    failed.value = true
  }
}
</script>

<template>
  <div class="source-channel">
    <template v-if="git">
      <strong>{{ tx('Git 源码版') }}</strong>
      <p>{{ tx('在项目根目录检查更新。确认后，先正常退出训练器和服务，再运行第二条命令。') }}</p>
      <button v-for="command in commands" :key="command" class="outline command" @click="copy(command)">
        <code>{{ command }}</code>
        <Check v-if="copied === command" :size="15" />
        <Copy v-else :size="15" />
        {{ copied === command ? tx('已复制') : tx('复制命令') }}
      </button>
      <p>{{ tx('检测到源码改动、文件冲突或分支分叉会停止。不会自动暂存或丢弃修改。') }}</p>
    </template>
    <template v-else-if="installation === 'source'">
      <strong>{{ tx('源码 ZIP') }}</strong>
      <p>{{ tx('这个目录没有 Git 记录。请将新版源码解压到新目录，运行安装命令，保留原目录。') }}</p>
      <code>python tools/source.py install</code>
    </template>
    <template v-else-if="installation === 'linux'">
      <strong>{{ tx('Linux 安装版') }}</strong>
      <p>{{ tx('从 GitHub Releases 选择新版 .run，安装到新目录，保留原工作区。') }}</p>
    </template>
    <p v-else-if="isDesktop">
      {{ tx('当前为源码工作区，已保护本地修改。使用独立安装版可在这里更新软件。') }}
    </p>
    <p v-else>{{ tx('请在 LP-LatentPilot 桌面应用的「设置 → 软件更新」中检查版本。') }}</p>
    <button v-if="isDesktop" class="outline" @click="copy(releases)">
      <Copy :size="15" />
      {{ copied === releases ? tx('已复制') : tx('复制发行版地址') }}
    </button>
    <a v-else :href="releases" target="_blank" rel="noopener noreferrer">
      GitHub Releases
      <ExternalLink :size="14" />
    </a>
    <p v-if="failed" role="status">
      {{ tx('复制失败，请手动选择文本。') }} {{ isDesktop ? releases : '' }}
    </p>
  </div>
</template>

<style scoped>
.source-channel {
  display: grid;
  justify-items: start;
  gap: 10px;
  line-height: 1.55;
  padding: 14px;
  border: 1px solid var(--line);
  background: var(--tint-bg);
}
p {
  color: var(--muted);
  margin: 0;
  user-select: text;
}
code {
  overflow-wrap: anywhere;
  white-space: normal;
  user-select: text;
  text-align: left;
  min-width: 0;
  margin-right: auto;
}
.command {
  display: flex;
  gap: 6px;
  width: 100%;
  height: auto;
  padding: 8px;
}
a {
  color: var(--a);
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
</style>
