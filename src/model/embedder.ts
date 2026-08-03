// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Ben Richardson
// Additional terms under AGPL section 7(b) apply — see ADDITIONAL-TERMS.md.

/**
 * The image embedder — MobileCLIP-S0's vision tower, and nothing else.
 *
 * Runs inside the pipeline worker. Everything about how this file is wired was verified against
 * the transformers.js source rather than its documentation, because three of the defaults are
 * actively wrong for this use.
 */

import {
  AutoProcessor,
  CLIPVisionModelWithProjection,
  RawImage,
  env,
  type PreTrainedModel,
  type Processor,
} from '@huggingface/transformers';
import { EMBED_DIM, MODEL_DTYPE, MODEL_ID, MODEL_REVISION } from './config.mjs';
import { PROBE_MIN_COSINE, PROBE_SIZE, cosine, makeProbe } from './probe.ts';
import { PROBE_REFERENCE } from './reference.ts';

export type Device = 'webgpu' | 'wasm';

export interface BackendReport {
  readonly device: Device;
  readonly dtype: string;
  /** Cosine of the self-check probe against the committed fp32 reference. */
  readonly probeCosine: number;
  /** Devices that were tried and rejected, with why. */
  readonly rejected: readonly string[];
  readonly threads: number;
}

/**
 * Point ONNX Runtime at binaries we serve ourselves.
 *
 * MUST run before the first session is created. Left alone, transformers.js sets wasmPaths to
 * `https://cdn.jsdelivr.net/npm/onnxruntime-web@<version>/dist/` — a third-party CDN request this
 * tool does not disclose and does not want. It only applies its default `if (!wasmPaths)`, so
 * setting it here wins.
 *
 * The Safari/other split mirrors the one in transformers.js exactly: Safari is served the plain
 * build and everything else the asyncify build.
 */
function configureRuntime(ortBase: string): number {
  // The base URL is passed IN from the main thread, never derived here. `import.meta.env.BASE_URL`
  // inside a worker resolves against the worker's own /assets/ location, which produces
  // .../assets/ort/... and a "no available backend found" failure at the first session — a real
  // trap, reproduced and then fixed by exactly this change.
  const base = ortBase.endsWith('/') ? ortBase : `${ortBase}/`;
  const isSafari = /^((?!chrome|android).)*safari/i.test(navigator.userAgent);
  const onnx = env.backends.onnx;
  if (onnx?.wasm) {
    onnx.wasm.wasmPaths = isSafari
      ? { mjs: `${base}ort-wasm-simd-threaded.mjs`, wasm: `${base}ort-wasm-simd-threaded.wasm` }
      : {
          mjs: `${base}ort-wasm-simd-threaded.asyncify.mjs`,
          wasm: `${base}ort-wasm-simd-threaded.asyncify.wasm`,
        };
  }
  // Nothing on disk to look for: the browser has no local model directory, and leaving this on
  // makes transformers.js probe a path that will always 404.
  env.allowLocalModels = false;

  /**
   * ONE thread, and this is not a choice.
   *
   * ORT's own logic: if numThreads is unset and `self.crossOriginIsolated` is false, it silently
   * sets numThreads = 1. GitHub Pages cannot send the COOP and COEP headers that would make a page
   * cross-origin isolated, so there is no SharedArrayBuffer and no thread pool, full stop.
   * Explicitly asking for more produces two console warnings and the same single thread.
   *
   * It is recorded and shown to the user rather than hidden, because it is the entire explanation
   * for why the throughput is what it is.
   */
  return typeof self !== 'undefined' && self.crossOriginIsolated ? (navigator.hardwareConcurrency ?? 1) : 1;
}

export interface LoadProgress {
  (stage: string, loaded: number, total: number): void;
}

export class Embedder {
  private model!: PreTrainedModel;
  private processor!: Processor;
  report!: BackendReport;

  /**
   * Load the vision tower and refuse to run on a backend that fails the probe.
   *
   * Devices are tried in order and each one has to prove itself. WebGPU is tried first because it
   * is materially faster where it works, and it is not trusted because it demonstrably cannot be:
   * transformers.js issue #1728 (open) reports quantised models returning embeddings with cosine
   * ~0 to their correct values on WebGPU while WASM is exact, and this model is a convolutional
   * hybrid — exactly the graph shape that gets mishandled.
   *
   * The probe is what makes offering WebGPU at all defensible. Without it the choice would be
   * between "slow but definitely right" and "fast and possibly silently destroying the user's
   * dataset", and only one of those is shippable.
   */
  async load(
    onProgress: LoadProgress,
    devices: readonly Device[] = ['webgpu', 'wasm'],
    ortBase = '/ort/',
  ): Promise<BackendReport> {
    const threads = configureRuntime(ortBase);
    this.processor = await AutoProcessor.from_pretrained(MODEL_ID, { revision: MODEL_REVISION });

    const rejected: string[] = [];
    for (const device of devices) {
      if (device === 'webgpu' && !('gpu' in navigator)) {
        rejected.push('webgpu: not available in this browser');
        continue;
      }
      try {
        onProgress(`loading the model (${device})`, 0, 1);
        const model = await CLIPVisionModelWithProjection.from_pretrained(MODEL_ID, {
          revision: MODEL_REVISION,
          // ALWAYS explicit. transformers.js has DEFAULT_DEVICE_DTYPE_MAPPING = { wasm: 'q8' }, so
          // omitting this on the WASM device silently loads the broken int8 export.
          dtype: MODEL_DTYPE,
          device,
          progress_callback: (p: { status?: string; loaded?: number; total?: number }) => {
            if (p.status === 'progress' && p.total) onProgress('downloading the model', p.loaded ?? 0, p.total);
          },
        });
        this.model = model;

        const probe = await this.embedRgba(makeProbe(), PROBE_SIZE, PROBE_SIZE);
        const c = cosine(probe, PROBE_REFERENCE);
        if (c < PROBE_MIN_COSINE) {
          rejected.push(`${device}: failed the self-check (cosine ${c.toFixed(3)}, needs ${PROBE_MIN_COSINE})`);
          await model.dispose?.();
          continue;
        }
        this.report = { device, dtype: MODEL_DTYPE, probeCosine: c, rejected, threads };
        return this.report;
      } catch (err) {
        rejected.push(`${device}: ${err instanceof Error ? err.message : String(err)}`);
      }
    }
    throw new Error(
      `No usable backend. ${rejected.join('; ')}. Loraprep will not group your photographs on numbers it cannot verify.`,
    );
  }

  /**
   * Embed one image from raw RGBA.
   *
   * transformers.js cannot take an ImageBitmap — `RawImage.read` accepts only
   * RawImage/string/URL/Blob/canvas and throws otherwise. It CAN take a `RawImage` built directly
   * from pixel data, which is what happens here: the caller has already decoded and downscaled
   * once for the perceptual hash, so re-decoding the original file just to hand it a Blob would
   * double the most expensive step in the pipeline.
   */
  async embedRgba(rgba: Uint8ClampedArray, width: number, height: number): Promise<Float32Array> {
    const image = new RawImage(rgba, width, height, 4);
    const inputs = await this.processor(image);
    const out = await this.model(inputs);
    // `image_embeds` by name, never a positional or fall-through read. The pipeline API returns
    // `last_hidden_state ?? logits ?? image_embeds`, so on an export that also emits patch tokens
    // it would hand back a [1, N, 768] tensor instead of the projected [1, 512] embedding — same
    // type, same plausibility, completely different meaning.
    const embeds = out['image_embeds'];
    if (!embeds) throw new Error('The model returned no image_embeds — this is not a CLIP vision export.');
    const data = embeds.data as Float32Array;
    if (data.length !== EMBED_DIM) {
      throw new Error(`Expected a ${EMBED_DIM}-dimension embedding, got ${data.length}.`);
    }
    return data;
  }

  async dispose(): Promise<void> {
    await this.model?.dispose?.();
  }
}
