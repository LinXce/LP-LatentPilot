<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import Modal from './Modal.vue'
defineProps<{ busy: boolean }>()
</script>
<template>
  <Modal :title="tx('正在退出')" class="exit-progress" close-locked hide-minimize>
    <div role="status">
      <strong>{{ tx('正在等待本机训练服务退出…') }}</strong>
      <p v-if="busy">{{ tx('正在等待训练正常停止。保存和核验检查点可能需要一些时间。') }}</p>
      <progress :aria-label="tx('等待本机服务退出')" />
    </div>
  </Modal>
</template>
<style scoped>
.modal.exit-progress {
  width: min(92vw, 410px);
}
.exit-progress p {
  color: var(--muted);
  line-height: 1.65;
}
.exit-progress progress {
  display: block;
  width: 100%;
  height: 6px;
  margin-top: 16px;
  accent-color: var(--a);
}
</style>
