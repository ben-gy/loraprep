// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Ben Richardson
// Additional terms under AGPL section 7(b) apply — see ADDITIONAL-TERMS.md.

/**
 * Copy the ONNX Runtime WebAssembly binaries into public/ort/.
 *
 * This exists for a privacy reason, not a packaging one. On import, transformers.js sets
 *
 *   ONNX_ENV.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${version}/dist/`
 *
 * unless wasmPaths is already set. Left alone, loraprep would silently make a request to a
 * third-party CDN — which is a claim on the privacy page this tool could not honestly make, and
 * would also mean the tool stops working the moment that CDN is unreachable. Serving the binaries
 * from our own origin keeps the runtime network surface at exactly one host besides ourselves
 * (Hugging Face, for the model), and it is what makes the offline promise true.
 *
 * The files CANNOT be bundled. ORT loads its WASM factory with
 * `import(/* @vite-ignore *\/ url)`, which Vite deliberately does not analyse, so the .mjs and the
 * .wasm have to exist as real files at a real path.
 *
 * Run automatically by `prebuild` and `predev`. The output is gitignored: it is 36 MB of somebody
 * else's build artefact, reproducible from node_modules in one second.
 */

import { copyFileSync, existsSync, mkdirSync, statSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '..');
const src = join(root, 'node_modules', 'onnxruntime-web', 'dist');
const dst = join(root, 'public', 'ort');

/**
 * Exactly the four files transformers.js names, and no others.
 *
 * It picks the pair by user agent: Safari gets the plain build, everything else gets the asyncify
 * build. Copying the set it actually asks for — rather than the whole 200 MB dist directory —
 * keeps the deploy honest about what it serves.
 */
const FILES = [
  'ort-wasm-simd-threaded.mjs',
  'ort-wasm-simd-threaded.wasm',
  'ort-wasm-simd-threaded.asyncify.mjs',
  'ort-wasm-simd-threaded.asyncify.wasm',
];

if (!existsSync(src)) {
  console.error(`[ort] onnxruntime-web is not installed — expected ${src}`);
  process.exit(1);
}

mkdirSync(dst, { recursive: true });

let total = 0;
for (const f of FILES) {
  const from = join(src, f);
  if (!existsSync(from)) {
    // A hard failure on purpose. A missing binary here does not break the build, it breaks the
    // application at runtime on the user's machine, which no test in this repo would catch.
    console.error(`[ort] MISSING ${f} in onnxruntime-web/dist — refusing to build a broken bundle`);
    process.exit(1);
  }
  copyFileSync(from, join(dst, f));
  total += statSync(from).size;
}

console.log(`[ort] copied ${FILES.length} files (${(total / 1048576).toFixed(1)} MB) -> public/ort/`);
