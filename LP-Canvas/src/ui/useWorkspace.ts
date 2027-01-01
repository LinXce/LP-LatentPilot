import { tx } from '../i18n/core.ts'
import { computed, nextTick, ref, watch } from 'vue'
import { activePage, returnToEditor } from '../flow/editor'
import { opened, pageBusy, resourcePage, titles, manage, type Item } from '../library/state'
import { editorVisible, panel } from '../run/state'
import { samplingSession, selectRun, chooseModel } from '../run/samplingSession'
import type { Run } from '../run/protocol'

export function useWorkspace() {
  const settings = ref<'appearance' | 'service'>()
  const section = ref<'sampling' | 'prompts'>()
  const session = samplingSession()
  const tool = computed(() => (settings.value ? 'settings' : section.value))
  const pageTitle = computed(() => {
    if (settings.value) return tx('设置')
    if (section.value === 'sampling') return tx('生图采样')
    if (section.value === 'prompts') return tx('提示词管理')
    return resourcePage.value ? tx('{0}管理', titles[resourcePage.value]) : ''
  })
  const backLabel = computed(() => {
    if (settings.value && section.value === 'sampling') return tx('返回生图采样')
    if (settings.value && section.value === 'prompts') return tx('返回提示词管理')
    if (settings.value && resourcePage.value) return tx('返回{0}管理', titles[resourcePage.value])
    if (panel.value) return tx('返回训练队列')
    return returnToEditor.value
  })
  let settingsOpener: HTMLElement | undefined
  let sectionOpener: HTMLElement | undefined
  function opener() {
    return document.activeElement instanceof HTMLElement ? document.activeElement : undefined
  }
  function showSettings(initial: 'appearance' | 'service' = 'appearance') {
    if (pageBusy.value || settings.value) return
    settingsOpener = opener()
    settings.value = initial
  }
  function showSection(next: 'sampling' | 'prompts') {
    if (pageBusy.value) return
    if (!section.value) sectionOpener = opener()
    settings.value = undefined
    opened.value = undefined
    section.value = next
  }
  function showSampling(run?: Run) {
    if (pageBusy.value) return
    showSection('sampling')
    if (run) {
      selectRun(session, run)
      session.mode = 'compare'
      session.result = 'latest'
    }
  }
  function useModel(item: Item, group: number) {
    if (pageBusy.value) return
    selectRun(session)
    chooseModel(session.local, item, group)
    showSampling()
  }
  function showModels() {
    if (pageBusy.value) return
    leaveTools()
    manage('model')
  }
  function leaveTools() {
    settings.value = undefined
    section.value = undefined
    settingsOpener = sectionOpener = undefined
  }
  async function back() {
    if (pageBusy.value) return
    const previous = settings.value ? settingsOpener : sectionOpener
    if (settings.value) {
      settings.value = undefined
      settingsOpener = undefined
    } else if (section.value) {
      section.value = undefined
      sectionOpener = undefined
    } else {
      opened.value = undefined
      return
    }
    await nextTick()
    const fallback = panel.value ? '.run-head .trial-action' : '.nav-rail [aria-current]'
    const button =
      previous?.isConnected && previous !== document.body
        ? previous
        : (document.querySelector<HTMLElement>(fallback) ??
          document.querySelector<HTMLElement>('.nav-rail [aria-current]'))
    button?.focus({ preventScroll: true })
  }
  watch(
    pageTitle,
    (title) => {
      editorVisible.value = !title
    },
    { flush: 'sync' },
  )
  watch(activePage, leaveTools)
  return {
    settings,
    showPrompts: () => showSection('prompts'),
    session,
    tool,
    pageTitle,
    backLabel,
    showSettings,
    showSampling,
    showModels,
    useModel,
    leaveTools,
    back,
  }
}
