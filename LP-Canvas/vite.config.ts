import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import { catalogPlugin } from './tools/catalogPlugin'
import pkg from './package.json'

export default defineConfig({
  plugins: [
    vue(),
    catalogPlugin(),
    {
      name: 'lp-offline-entry',
      apply: 'build',
      // One local script, also usable with file:// without an HTTP server.
      transformIndexHtml: {
        order: 'post',
        handler(html) {
          return html
            .replace(/<script type="module" crossorigin src=/g, '<script defer src=')
            .replace(/<link rel="stylesheet" crossorigin href=/g, '<link rel="stylesheet" href=')
        },
      },
    },
  ],
  base: './',
  // Local training runs and previous benchmark builds are never app entries.
  optimizeDeps: { entries: ['index.html'] },
  build: {
    modulePreload: false,
    rollupOptions: { output: { format: 'iife', inlineDynamicImports: true } },
  },
  define: { __CANVAS_VERSION__: JSON.stringify(pkg.version) },
  server: {
    port: 5173,
    watch: { ignored: ['**/local/**'] },
    strictPort: true,
    host: '127.0.0.1',
    proxy: { '/api': { target: process.env.LP_BACKEND || 'http://127.0.0.1:7357', changeOrigin: false } },
  },
})
