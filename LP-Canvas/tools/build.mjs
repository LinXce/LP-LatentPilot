import { parseArgs } from 'node:util'
import { build } from 'vite'

// Keep each entry self-contained. A shared module graph would break the
// offline file:// editor and could pull the editor runtime into the monitor.
const {
  values: { outDir },
} = parseArgs({ options: { outDir: { type: 'string', default: 'dist' } } })
await build({ build: { outDir } })
await build({
  build: {
    outDir,
    emptyOutDir: false,
    copyPublicDir: false,
    rollupOptions: { input: 'monitor.html' },
  },
})
