<script setup lang="ts">
import { computed } from 'vue'
import { Box, Database, Workflow, Plus } from '@lucide/vue'
import { tx } from '../i18n/core.ts'
import { supportsSets, titles, type Kind } from './state'
const props = defineProps<{
  kind: Kind
  modelPage: boolean
  hasTarget: boolean
  pairsOnly: boolean
  filtered: boolean
}>()
defineEmits<{ create: []; clear: [] }>()
const icons = { model: Box, dataset: Database, workflow: Workflow }
const title = computed(() => titles[props.kind])
const workflow = computed(() => props.kind === 'workflow')
</script>
<template>
  <section class="model-guide" v-if="modelPage && !filtered">
    <h2>{{ tx('接入第一套底模') }}</h2>
    <p>{{ tx('已有 ComfyUI 时，选择整合包最外层即可。导入只保存路径，不会复制权重。') }}</p>
    <dl>
      <dt>{{ tx('主模型 DiT') }}</dt>
      <dd>{{ tx('选择 MOSS-Image Base / SFT、Anima 或 Krea 2 的权重。') }}</dd>
      <dt>{{ tx('文本编码器') }}</dt>
      <dd>{{ tx('把文本标签转换为模型能理解的特征。') }}</dd>
      <dt>VAE</dt>
      <dd>{{ tx('负责图像和潜空间之间的转换。') }}</dd>
      <dt>{{ tx('分词器') }}</dt>
      <dd>{{ tx('通常随 ComfyUI 或底模一起安装，选择根目录更容易找到。') }}</dd>
    </dl>
    <p>
      {{
        tx(
          '分件不齐时，可在扫描结果里只下载缺少的部分。添加后，{0}。',
          hasTarget ? tx('在下方选择目标节点并点「填入模型路径」') : tx('点击「添加到画布」创建底模节点'),
        )
      }}
    </p>
  </section>
  <div class="shelf-empty" v-else>
    <component :is="icons[kind]" />
    <h2>
      {{
        filtered
          ? tx('没有匹配的资源')
          : workflow
            ? tx('保存常用工作流')
            : kind === 'model'
              ? tx('为模型绑定本机路径')
              : tx('管理图片与文本标签')
      }}
    </h2>
    <p v-if="!filtered">
      {{
        workflow
          ? tx('保存当前画布，之后可从「打开工作流」继续编辑。')
          : kind === 'model'
            ? supportsSets
              ? tx('为底模添加完整管线或分件路径。同一底模可保存多套路径。')
              : tx('选择底模类型和本地管线，或单独指定分件。')
            : pairsOnly
              ? tx('选择正负方向的图片目录，按相对子目录与文件名配对。')
              : supportsSets
                ? tx('添加图片目录和文本标签，再在工作流中设置训练和验证选项。')
                : tx('保存图片目录和文本标签等设置。')
      }}
    </p>
    <button v-if="!filtered && !modelPage" class="outline empty-action" @click="$emit('create')">
      <Plus :size="16" />
      {{ workflow ? tx('保存此画布') : pairsOnly ? tx('创建图片对') : tx('创建{0}条目', title) }}
    </button>
    <button v-if="filtered" class="outline" @click="$emit('clear')">{{ tx('清除搜索') }}</button>
  </div>
</template>
