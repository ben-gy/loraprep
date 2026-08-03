// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Ben Richardson
// Additional terms under AGPL section 7(b) apply — see ADDITIONAL-TERMS.md.

/**
 * Decode a photograph to the fixed working grid, and measure it.
 *
 * THIS RUNS IN ITS OWN WORKER, SEPARATE FROM INFERENCE, AND THAT SEPARATION IS THE SINGLE BIGGEST
 * PERFORMANCE DECISION IN THE TOOL. Measured on an M3 Pro across two Chrome builds: a warm ONNX
 * Runtime session embeds an image in 138 ms — but the moment `createImageBitmap` and `session.run`
 * alternate inside one loop, inference degrades to about 1,050 ms. That is 7.6x, it reproduces
 * with images as small as 2.8 megapixels, and partial separation does not help (interleaving in
 * batches of eight still measured 1,037 ms). Only full phase separation restored 141 ms.
 *
 * So the inference worker never touches an image decoder, and these workers never touch the model.
 * The two phases also pipeline: decode is ~180 ms for a 12-megapixel phone photo and inference is
 * ~140 ms, so with more than one decoder the wall-clock is the slower of the two rather than the
 * sum of both.
 *
 * A note on a mitigation that does NOT work, so nobody re-adds it: passing `resizeWidth` and
 * `resizeHeight` to `createImageBitmap` is not a saving in Chromium. On the same 12-megapixel
 * file, a full decode measured 285 ms while resize-on-decode measured 318-338 ms depending on
 * quality — Chrome decodes the whole frame and then resamples it. The options are kept for
 * correctness on engines that do honour them, never for speed.
 */

import { WORK_SIZE, dhash, flatness, toGray, varianceOfLaplacian } from '../core/image.ts';
import { HEADER_BYTES, readDimensions } from '../core/dimensions.ts';
import type { ImageRecord } from '../core/types.ts';

export interface DecodeRequest {
  readonly id: number;
  readonly path: string;
  readonly file: File;
  /** False when the run is hash-only, so the pixel buffer is never copied out. */
  readonly wantPixels: boolean;
}

export type DecodeResponse =
  | { readonly kind: 'ok'; readonly record: ImageRecord; readonly rgba: ArrayBuffer | null }
  | { readonly kind: 'fail'; readonly id: number; readonly path: string; readonly reason: string };

let canvas: OffscreenCanvas | null = null;
let ctx: OffscreenCanvasRenderingContext2D | null = null;

async function decode(file: File): Promise<Uint8ClampedArray> {
  let bitmap: ImageBitmap;
  try {
    bitmap = await createImageBitmap(file, {
      resizeWidth: WORK_SIZE,
      resizeHeight: WORK_SIZE,
      resizeQuality: 'high',
    });
  } catch {
    // Some engines reject the options object rather than ignoring it. The result is identical.
    bitmap = await createImageBitmap(file);
  }
  if (!ctx) {
    canvas = new OffscreenCanvas(WORK_SIZE, WORK_SIZE);
    ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('This browser would not give the worker a 2D canvas context.');
  }
  ctx.drawImage(bitmap, 0, 0, WORK_SIZE, WORK_SIZE);
  const rgba = ctx.getImageData(0, 0, WORK_SIZE, WORK_SIZE).data;
  // Closed immediately, always. A retained ImageBitmap holds memory the collector reclaims late,
  // and this runs thousands of times.
  bitmap.close();
  return rgba;
}

self.onmessage = (e: MessageEvent<DecodeRequest>): void => {
  const req = e.data;
  void (async () => {
    try {
      const rgba = await decode(req.file);
      const head = new Uint8Array(await req.file.slice(0, HEADER_BYTES).arrayBuffer());
      const { width, height } = readDimensions(head) ?? { width: 0, height: 0 };
      const gray = toGray(rgba);
      const { variance, meanAbs } = varianceOfLaplacian(gray, WORK_SIZE, WORK_SIZE);

      const record: ImageRecord = {
        id: req.id,
        path: req.path,
        name: req.path.split('/').pop() ?? req.path,
        bytes: req.file.size,
        type: req.file.type || 'image/*',
        width,
        height,
        hash: dhash(gray, WORK_SIZE, WORK_SIZE),
        sharpness: variance,
        edgeDensity: meanAbs,
        flatness: flatness(gray),
      };

      if (!req.wantPixels) {
        const msg: DecodeResponse = { kind: 'ok', record, rgba: null };
        (self as unknown as DedicatedWorkerGlobalScope).postMessage(msg);
        return;
      }
      // A copy, because the ImageData buffer belongs to the reused canvas and cannot be detached.
      const out = new Uint8ClampedArray(rgba).buffer as ArrayBuffer;
      const msg: DecodeResponse = { kind: 'ok', record, rgba: out };
      (self as unknown as DedicatedWorkerGlobalScope).postMessage(msg, [out]);
    } catch (err) {
      const msg: DecodeResponse = {
        kind: 'fail',
        id: req.id,
        path: req.path,
        reason: err instanceof Error ? err.message : String(err),
      };
      (self as unknown as DedicatedWorkerGlobalScope).postMessage(msg);
    }
  })();
};
