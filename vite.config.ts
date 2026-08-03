// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Ben Richardson
// Additional terms under AGPL section 7(b) apply — see ADDITIONAL-TERMS.md.

import { defineConfig, type Plugin } from 'vitest/config';
import { VitePWA } from 'vite-plugin-pwa';

/**
 * Drop the dead ONNX Runtime WASM asset Vite emits.
 *
 * ORT contains `new URL('ort-wasm-simd-threaded.asyncify.wasm', import.meta.url)`, which Vite
 * statically resolves and emits as a 23.5 MB hashed asset — and which is then NEVER FETCHED,
 * because the runtime resolves its binaries through `env.wasm.wasmPaths`, which this application
 * points at its own `/ort/` directory (see scripts/copy-ort.mjs). Left alone it puts 23.5 MB of
 * unreachable bytes into every deploy.
 *
 * The `public/ort/` copies are unaffected: they are copied verbatim by Vite's publicDir step and
 * never enter the bundle graph, so they are not visible here.
 */
function dropUnusedOrtWasm(): Plugin {
  return {
    name: 'loraprep:drop-unused-ort-wasm',
    generateBundle(_options, bundle) {
      for (const [file, chunk] of Object.entries(bundle)) {
        if (chunk.type === 'asset' && /ort-wasm-.*\.wasm$/.test(file)) delete bundle[file];
      }
    },
  };
}

export default defineConfig({
  base: '/',
  build: {
    target: 'es2022',
    sourcemap: true,
  },
  worker: {
    format: 'es',
  },
  resolve: {
    // transformers.js keeps module-level state (env, the session cache). Two copies in the graph
    // means the wasmPaths override set on one is invisible to the other.
    dedupe: ['@huggingface/transformers'],
  },
  plugins: [
    dropUnusedOrtWasm(),
    VitePWA({
      registerType: 'autoUpdate',
      includeAssets: ['favicon.svg', 'apple-touch-icon.png', 'robots.txt', 'sitemap.xml'],
      workbox: {
        // zip covers the demo sample. The ORT binaries and the model are deliberately NOT
        // precached — they are 36 MB and 22 MB respectively, served and HTTP-cached on demand.
        globPatterns: ['**/*.{js,css,html,svg,png,ico,txt,zip}'],
        globIgnores: ['**/ort/**'],
        maximumFileSizeToCacheInBytes: 4 * 1024 * 1024,
      },
      manifest: {
        id: '/',
        name: 'Loraprep — clean a LoRA training set',
        short_name: 'Loraprep',
        description:
          'Turn a folder of photos into a clean, deduplicated LoRA training set — entirely in your browser.',
        start_url: '/',
        scope: '/',
        display: 'standalone',
        theme_color: '#0d0b12',
        background_color: '#0d0b12',
        categories: ['developer', 'utilities', 'photo'],
        icons: [
          { src: '/icon-192.png', sizes: '192x192', type: 'image/png', purpose: 'any' },
          { src: '/icon-512.png', sizes: '512x512', type: 'image/png', purpose: 'any' },
          { src: '/icon-maskable-512.png', sizes: '512x512', type: 'image/png', purpose: 'maskable' },
          { src: '/apple-touch-icon.png', sizes: '180x180', type: 'image/png', purpose: 'any' },
          { src: '/favicon.svg', sizes: 'any', type: 'image/svg+xml', purpose: 'any' },
        ],
      },
    }),
  ],
  test: {
    environment: 'jsdom',
    globals: true,
  },
});
