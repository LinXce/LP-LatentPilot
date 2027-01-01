<script setup lang="ts">
import { ClipboardCheck, LibraryBig } from '@lucide/vue'
import { readonly } from '../flow/editor'
import { showLibrary } from '../library/state'
import { online } from '../client'
import { preflight } from '../flow/preflight'
import type { Block } from '../flow/types'
defineProps<{ node: Block }>()
</script>
<template>
  <button
    v-if="!readonly && ['model', 'dataset', 'subset'].includes(node.kind)"
    class="form-library"
    @click="showLibrary(node.kind === 'model' ? 'model' : 'dataset', node.id)"
  >
    <LibraryBig :size="14" />
    {{
      node.kind === 'model' ? '从模型库选用' : node.kind === 'dataset' ? '从数据集库添加' : '从数据集库选用'
    }}
  </button>
  <button
    v-if="!readonly && ['model', 'dataset'].includes(node.kind)"
    class="form-verify"
    :disabled="!online"
    @click="preflight(node.kind as 'model' | 'dataset', node.id)"
  >
    <ClipboardCheck :size="14" />
    {{ node.kind === 'model' ? '检查模型' : '检查数据集' }}
  </button>
</template>
