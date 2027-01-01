import { computed, shallowRef, watch, type Ref } from 'vue'
import { motion } from '../theme'
import type { Block, View } from '../flow/types'
import { height, width } from '../flow/dimensions'
import { inWorld } from '../viewport'

type Read<T> = Readonly<Ref<T>>

// Only the presentation is staged. Positions, sockets and the editable
// graph stay authoritative even while reversing a wheel gesture.
interface CardView {
  visible: Read<Block[]>
  compact: Read<boolean>
  dense: Read<boolean>
  selected: Read<Set<string>>
  view: Read<View>
  size: Read<{ w: number; h: number }>
}

export function useCardPresentation({ visible, compact, dense, selected, view, size }: CardView) {
  const delayed = shallowRef<Set<string>>()
  const animateCards = computed<boolean>(
    (previous) =>
      motion.value && !dense.value && !delayed.value && visible.value.length <= (previous ? 32 : 24),
  )
  watch([compact, motion], ([small, animate], [wasSmall, wasAnimated], cleanup) => {
    delayed.value = undefined
    // CSS respects the media rule immediately. Complete in-flight native
    // animations too, including a leave that still owns an inert editor.
    if (!animate && wasAnimated) {
      for (const animation of document.getAnimations())
        if (animation.id === detailAnimation) animation.finish()
    }
    if (small || !wasSmall || !animate || visible.value.length <= 24) return
    const center = inWorld(view.value, { x: size.value.w / 2, y: size.value.h / 2 })
    const distance = (n: Block) =>
      Math.abs(n.x + width(n) / 2 - center.x) + Math.abs(n.y + height(n) / 2 - center.y)
    const cards = visible.value.filter((n) => !n.folded).sort((a, b) => distance(a) - distance(b))
    if (cards.length <= 24) return
    // Build the centre immediately, then the periphery over at most two frames.
    const batch = Math.ceil(cards.length / 3)
    let handle = 0
    function reveal(start: number) {
      delayed.value = start < cards.length ? new Set(cards.slice(start).map((n) => n.id)) : undefined
      if (delayed.value) handle = requestAnimationFrame(() => reveal(start + batch))
    }
    reveal(batch)
    cleanup(() => cancelAnimationFrame(handle))
  })
  function summary(id: string) {
    return compact.value || (!!delayed.value?.has(id) && !selected.value.has(id))
  }
  return { summary, animateCards }
}

// Vue's CSS leave hook forces layout once per departing card. These native
// animations can start together and can reverse even during the entry delay.
const entryDelay = 35
const detailAnimation = 'lp-card-detail'
const appearing = new WeakMap<Element, Animation>()
const frames = [
  { opacity: 0, transform: 'translateY(6px)' },
  { opacity: 1, transform: 'none' },
]
export const cardTransition = {
  onEnter(el: Element) {
    if (document.hidden) return
    const rise = el.animate(frames, {
      id: detailAnimation,
      duration: 175,
      delay: entryDelay,
      fill: 'backwards',
      easing: 'cubic-bezier(.22,.8,.25,1)',
    })
    appearing.set(el, rise)
    rise.onfinish = rise.oncancel = () => appearing.delete(el)
  },
  onLeave(el: Element, done: () => void) {
    if (document.hidden) return done()
    el.setAttribute('inert', '')
    let fade = appearing.get(el)
    if (fade) {
      appearing.delete(el)
      if (Number(fade.currentTime) <= entryDelay) {
        fade.cancel()
        return done()
      }
      fade.reverse()
    } else {
      fade = el.animate(frames, {
        id: detailAnimation,
        direction: 'reverse',
        duration: 115,
        easing: 'ease-out',
        fill: 'forwards',
      })
    }
    fade.onfinish = fade.oncancel = done
  },
}
