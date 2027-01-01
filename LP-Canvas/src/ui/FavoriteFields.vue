<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { ArrowDown, ArrowUp, Star } from '@lucide/vue'
import { computed } from 'vue'
import { favoriteKey, favoriteName, favorites, moveFavorite, toggleFavorite } from '../flow/favoriteFields'
import { useBranchSettings } from './useBranchSettings'
import ParameterFields from './ParameterFields.vue'

defineProps<{ prefix: string }>()
const { sections, target } = useBranchSettings()
const entries = computed(() => {
  const active = target.value ? sections.value : []
  return favorites.value.map((key) => ({
    key,
    owners: active.flatMap(({ node, name, shared, rows }) => {
      const fields = rows.filter(
        (row) =>
          favoriteKey(row.key) === key ||
          (key === 'lora.dora' &&
            node.kind === 'adapter' &&
            row.key === 'components.adapter' &&
            (row.value === 'lora' || row.value === 'dora') &&
            !favorites.value.includes('components.adapter')),
      )
      return fields.length ? [{ node, name, shared, fields }] : []
    }),
  }))
})
</script>

<template>
  <section class="favorite-fields" :aria-label="tx('常用参数')">
    <h3>
      <Star :size="16" />
      {{ tx('常用参数') }}
      <small>{{ favorites.length }}</small>
    </h3>
    <p v-if="!favorites.length">
      {{ tx('点击参数名旁的 ☆，把常改的参数放在这里。收藏顺序可跨工作流保留，参数值随当前任务变化。') }}
    </p>
    <p v-else-if="!target">{{ tx('请先选择训练目标，查看对应的参数。') }}</p>
    <p v-else>{{ tx('直接编辑当前训练目标的参数。已共享的节点会同步影响其他任务。') }}</p>
    <div class="favorite-grid">
      <article v-for="(item, i) in entries" :key="item.key" :data-favorite="item.key">
        <header>
          <strong>
            {{ item.owners.length ? item.owners.map((o) => o.name).join(' · ') : favoriteName(item.key) }}
          </strong>
          <button
            :title="tx('上移')"
            :aria-label="tx('上移 {0}', favoriteName(item.key))"
            :disabled="i === 0"
            @click="moveFavorite(item.key, -1)"
          >
            <ArrowUp :size="14" />
          </button>
          <button
            :title="tx('下移')"
            :aria-label="tx('下移 {0}', favoriteName(item.key))"
            :disabled="i === entries.length - 1"
            @click="moveFavorite(item.key, 1)"
          >
            <ArrowDown :size="14" />
          </button>
          <button v-if="!item.owners.length" :title="tx('取消收藏')" @click="toggleFavorite(item.key)">
            <Star :size="14" fill="currentColor" />
          </button>
        </header>
        <p v-if="!item.owners.length">{{ tx('当前任务未接入或未启用这项设置。') }}</p>
        <div v-for="owner in item.owners" :key="owner.node.id">
          <small v-if="item.owners.length > 1 || owner.shared > 1">
            {{ owner.name }} {{ owner.shared > 1 ? tx(' · {0} 个任务共用', owner.shared) : '' }}
          </small>
          <ParameterFields
            :current="owner.node"
            :fields="owner.fields"
            :prefix="prefix + owner.node.id + '-'"
          />
        </div>
      </article>
    </div>
  </section>
</template>
<style scoped>
.favorite-fields {
  min-height: 0;
  overflow: auto;
  padding: 16px;
}
.favorite-fields h3,
.favorite-fields header {
  display: flex;
  align-items: center;
  gap: 6px;
  margin: 0;
}
.favorite-fields h3 {
  font-size: 15px;
}
.favorite-fields p,
.favorite-fields small {
  color: var(--sub);
  font-size: 12px;
  line-height: 1.6;
}
.favorite-fields p {
  margin: 6px 0 14px;
}
.favorite-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 350px), 1fr));
  align-items: start;
  gap: 12px;
}
article {
  min-width: 0;
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  padding: 10px;
}
header {
  color: var(--a);
  font-size: 12px;
}
header strong {
  margin-right: auto;
  overflow-wrap: anywhere;
}
header button {
  padding: 4px;
}
</style>
