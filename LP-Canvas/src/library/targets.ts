import { tx } from '../i18n/core.ts'
import { computed, ref, watch, type Ref } from 'vue'
import { doc, current } from '../flow/editor'
import { specs } from '../client'
import { users } from '../flow/branches'
import { display } from '../flow/labels'
import { modelKey } from '../flow/catalog'
import { effective } from '../flow/modules'
import { resolved } from '../flow/resources'
import { opened, type Kind } from './state'
import type { Block } from '../flow/types'
import { isTextSlider } from '../flow/slider'
export function useTargets(kind: Ref<Kind>, paired: Ref<boolean>) {
  const target = ref(''),
    directoryOnly = ref(false)
  function describe(n: Block, i: number) {
    const prefix = n.label || specs.value[n.kind]?.title || n.kind
    const p = effective(doc.value, n)
    const detail =
      n.kind === 'model'
        ? display(p[modelKey] ?? 'moss_image_base')
        : n.kind === 'slider'
          ? tx('配对图片')
          : n.kind === 'dataset'
            ? tx('添加数据集')
            : p['data.directory']
              ? resolved(String(p['data.directory'])).split(/[/\\]/).at(-1)
              : tx('未绑定')
    return prefix + ' ' + (i + 1) + ' · ' + detail
  }
  const targets = computed(() => {
    if (kind.value === 'workflow') return []
    const types = kind.value === 'model' ? ['model'] : paired.value ? ['slider'] : ['subset', 'dataset']
    return types.flatMap((t) =>
      doc.value.nodes
        .filter(
          (n) =>
            n.kind === t &&
            n.version === specs.value[t]?.version &&
            (t !== 'slider' || !isTextSlider(n.params)),
        )
        .map((n, i) => ({ id: n.id, name: describe(n, i), node: n })),
    )
  })
  const host = computed(() => targets.value.find((t) => t.id === target.value)?.node)
  const shared = computed(() => (host.value ? users(doc.value, host.value.id).length : 0))
  const append = computed(() => host.value?.kind === 'dataset')
  watch(
    // A root refresh only changes displayed paths. Never reset an explicitly selected
    // destination when a picker returns or a second directory becomes available.
    [kind, doc, paired],
    () => {
      const list = targets.value
      const preferred = opened.value?.host ?? current.value?.id
      const active = list.find((t) => users(doc.value, t.id).some((u) => u.id === doc.value.target))
      target.value = (list.find((t) => t.id === preferred) ?? active ?? list[0])?.id ?? ''
    },
    { immediate: true },
  )
  watch(
    host,
    (n) => {
      directoryOnly.value = n?.kind === 'subset' && !!effective(doc.value, n)['data.directory']
    },
    { immediate: true },
  )
  return { host, target, targets, directoryOnly, shared, append }
}
