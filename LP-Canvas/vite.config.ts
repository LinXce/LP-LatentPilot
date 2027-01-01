import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import pkg from './package.json'

export default defineConfig({
  plugins: [
    vue(),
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
  build: {
    modulePreload: false,
    rollupOptions: { output: { format: 'iife', inlineDynamicImports: true } },
  },
  define: { __CANVAS_VERSION__: JSON.stringify(pkg.version) },
  server: {
    port: 5173,
    strictPort: true,
    host: '127.0.0.1',
    proxy: { '/api': { target: process.env.LP_BACKEND || 'http://127.0.0.1:7357', changeOrigin: false } },
  },
})
