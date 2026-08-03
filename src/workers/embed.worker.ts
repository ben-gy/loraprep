// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Ben Richardson
// Additional terms under AGPL section 7(b) apply — see ADDITIONAL-TERMS.md.

/**
 * The inference worker. It owns the ONNX session and NEVER decodes an image.
 *
 * See decode.worker.ts for the measurement behind that rule: alternating `createImageBitmap` with
 * `session.run` on one thread degrades inference from 138 ms to about 1,050 ms.
 *
 * It also carries a watchdog. If inference time creeps past twice the warm baseline anyway — a
 * degraded session was observed to STAY degraded for the rest of a run in one Chrome build — the
 * session is rebuilt, which was measured at 791 ms and fully restored the 138 ms baseline. Paying
 * 0.8 s once beats paying 900 ms extra on every remaining image.
 */

import { EMBED_DIM } from '../model/config.mjs';
import { Embedder, type BackendReport } from '../model/embedder.ts';
import { WORK_SIZE } from '../core/image.ts';

export type EmbedRequest =
  | { readonly kind: 'load'; readonly ortBase: string }
  | { readonly kind: 'embed'; readonly id: number; readonly rgba: ArrayBuffer }
  | { readonly kind: 'dispose' };

export type EmbedResponse =
  | { readonly kind: 'ready'; readonly report: BackendReport }
  | { readonly kind: 'progress'; readonly loaded: number; readonly total: number }
  | { readonly kind: 'vector'; readonly id: number; readonly vector: ArrayBuffer }
  | { readonly kind: 'log'; readonly level: 'info' | 'good' | 'warn' | 'error'; readonly message: string }
  | { readonly kind: 'error'; readonly message: string };

const post = (m: EmbedResponse, transfer: Transferable[] = []): void =>
  (self as unknown as DedicatedWorkerGlobalScope).postMessage(m, transfer);

let embedder: Embedder | null = null;
let ortBase = '';
let baseline = 0;
let slowRuns = 0;

/** Rebuild the session when it has clearly degraded, rather than limping to the end of the run. */
async function watchdog(elapsed: number): Promise<void> {
  if (baseline === 0) {
    baseline = elapsed;
    return;
  }
  baseline = Math.min(baseline, elapsed);
  if (elapsed < baseline * 2.5) {
    slowRuns = 0;
    return;
  }
  if (++slowRuns < 4) return;
  slowRuns = 0;
  post({ kind: 'log', level: 'warn', message: 'Inference slowed down — rebuilding the model session.' });
  await embedder?.dispose();
  embedder = new Embedder();
  await embedder.load(() => {}, undefined, ortBase);
  post({ kind: 'log', level: 'good', message: 'Session rebuilt.' });
}

self.onmessage = (e: MessageEvent<EmbedRequest>): void => {
  const req = e.data;
  void (async () => {
    try {
      if (req.kind === 'load') {
        ortBase = req.ortBase;
        embedder = new Embedder();
        const report = await embedder.load(
          (_stage, loaded, total) => post({ kind: 'progress', loaded, total }),
          undefined,
          ortBase,
        );
        post({ kind: 'ready', report });
        return;
      }
      if (req.kind === 'dispose') {
        await embedder?.dispose();
        embedder = null;
        return;
      }
      if (!embedder) throw new Error('The model was not loaded before an image was sent to it.');
      const t0 = performance.now();
      const rgba = new Uint8ClampedArray(req.rgba);
      const vec = await embedder.embedRgba(rgba, WORK_SIZE, WORK_SIZE);
      // A copy: the tensor's buffer belongs to the runtime and may be reused for the next run.
      const out = new Float32Array(EMBED_DIM);
      out.set(vec.subarray(0, EMBED_DIM));
      const buf = out.buffer as ArrayBuffer;
      post({ kind: 'vector', id: req.id, vector: buf }, [buf]);
      await watchdog(performance.now() - t0);
    } catch (err) {
      post({ kind: 'error', message: err instanceof Error ? err.message : String(err) });
    }
  })();
};
