import { tx } from '../i18n/core.ts'
import { computed, ref, watch, type Ref } from 'vue'
import { doc, current } from '../flow/editor'
import { specs } from '../client'
import { users } from '../flow/branches'
import { display } from '../flow/labels'
import { modelKey } from '../flow/catalog'
import { effective } from '../flow/modules'
import { resolved } from '../flow/resources'
import { opened, type Kind, type Item } from './state'
import type { Block, Params } from '../flow/types'
import { isTextSlider } from '../flow/slider'
import { emptySlot } from './subsets'
import { selectedItem } from './collections'

export function useTargets(kind: Ref<Kind>, row: Ref<Item | undefined>, pairsOnly: Ref<boolean>) {
  const paired = computed(
    () => pairsOnly.value || (kind.value === 'dataset' && !!row.value?.collection?.paired),
  )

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
  const choiceIndex = ref(0)
  watch(
    row,
    (item) => {
      choiceIndex.value = item?.collection?.primary ?? 0
    },
    { flush: 'sync' },
  )
  const choice = computed(() => row.value && selectedItem(row.value, choiceIndex.value))
  const multiData = computed(
    () => row.value?.kind === 'dataset' && (row.value.collection?.entries.length ?? 0) > 1,
  )
  const slot = computed(() => emptySlot(doc.value, host.value))
  const empty = computed(() => multiData.value && slot.value)
  const trainsHoldout = computed(
    () =>
      choice.value?.kind === 'dataset' &&
      (choice.value.payload as Params)['data.validation_only'] === true &&
      host.value?.kind === 'subset' &&
      (directoryOnly.value || !slot.value) &&
      !effective(doc.value, host.value)['data.validation_only'],
  )
  const different = computed(() => {
    if (choice.value?.kind !== 'model' || !host.value) return
    const next = (choice.value.payload as Params)[modelKey]
    return next !== (host.value.params[modelKey] ?? 'moss_image_base') ? display(next) : ''
  })
  const action = computed(() =>
    paired.value
      ? host.value
        ? tx('填入正负目录')
        : tx('新建 Slider LoRA')
      : !host.value
        ? tx('添加到画布')
        : append.value
          ? tx('添加数据集')
          : kind.value === 'model'
            ? tx('填入模型路径')
            : directoryOnly.value
              ? tx('填入数据目录')
              : tx('应用目录与标签'),
  )

  const effect = computed(() => {
    if (empty.value)
      return tx(
        '「接入整组」会先填入空白的「数据集」节点，再把其余数据集按顺序接到「数据集处理」，可一次撤销。',
      )
    if (!host.value || !choice.value || choice.value.issues.length) return ''
    if (choice.value.kind === 'model')
      return tx('将替换目标的全部模型路径。未指定的分件恢复自动查找，离线和下载设置保持不变。')
    if (append.value) return tx('将新建「数据集」节点，并追加到「数据集处理」的输入末尾，保留现有顺序。')
    if (directoryOnly.value)
      return tx(
        '只更换图片目录，保留子目录、文本标签和训练设置。切换目录会清除旧图片的裁切、排除和独立蒙版。',
      )
    return tx('更新目录、独立蒙版、图片调整和文本标签，保留节点的训练和验证设置。')
  })
  return {
    host,
    target,
    targets,
    directoryOnly,
    shared,
    append,
    paired,
    choice,
    choiceIndex,
    multiData,
    empty,
    trainsHoldout,
    different,
    action,
    effect,
  }
}
