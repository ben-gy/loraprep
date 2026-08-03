// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Ben Richardson
// Additional terms under AGPL section 7(b) apply — see ADDITIONAL-TERMS.md.

/**
 * The self-check probe.
 *
 * A quantised ONNX export can be numerically broken in a way that is completely silent: the model
 * loads, inference succeeds, embeddings come out with the right shape and plausible magnitudes,
 * and every image looks similar to every other one. That is not hypothetical here — the 11.8 MB
 * int8 export of this very model has a cosine similarity of 0.09 against its own fp32 output, and
 * gives four unrelated photographs pairwise cosines of 0.73-0.88 where the correct answer is
 * 0.08-0.17. A tool that grouped photographs on those numbers would confidently delete half of
 * somebody's dataset.
 *
 * So loraprep does not trust its own model: at startup it embeds a fixed synthetic image and
 * compares the result against a reference vector committed to this repository. Below the
 * threshold, the backend is rejected and the tool says so rather than proceeding.
 *
 * The probe is GENERATED IN CODE rather than loaded from a file, on both sides. That removes the
 * decoder and the resampler from the comparison entirely: the reference vector and the runtime
 * vector are computed from byte-identical pixel data, so a mismatch can only mean the inference
 * itself is wrong. `scripts/make-reference.mjs` produces the committed vector using the same
 * function.
 */

/** MobileCLIP-S0's vision tower has a hard-coded 256x256 input; the probe is generated at that size. */
export const PROBE_SIZE = 256;

/**
 * A deterministic RGBA image with structure at several spatial frequencies.
 *
 * Not a gradient and not noise. A flat or purely random image is a poor probe because a broken
 * quantisation can still produce a stable answer for it; this has smooth regions, hard edges and
 * fine texture, so a collapse in any part of the network moves the output.
 */
export function makeProbe(): Uint8ClampedArray {
  const n = PROBE_SIZE;
  const px = new Uint8ClampedArray(n * n * 4);
  let s = 0x9e3779b9 >>> 0;
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      const grain = ((s >>> 24) & 31) - 16;
      const wave = 90 + 60 * Math.sin((x / n) * 7.3) + 45 * Math.cos((y / n) * 4.1);
      const checker = (x >> 5) % 2 === (y >> 5) % 2 ? 34 : -34;
      const disc = (x - 96) * (x - 96) + (y - 150) * (y - 150) < 3600 ? 58 : 0;
      const i = (y * n + x) * 4;
      px[i] = wave + checker + disc + grain;
      px[i + 1] = wave * 0.82 + checker * 0.6 + grain;
      px[i + 2] = wave * 0.55 + disc * 0.4 + grain;
      px[i + 3] = 255;
    }
  }
  return px;
}

/**
 * Cosine below which a backend is rejected.
 *
 * The verified spread makes this an easy call rather than a tuned constant: a correct backend
 * measures 1.000 against the reference (fp16 was 0.99999 on three separate images), and the known
 * broken one measures 0.09. There is no ambiguous middle to worry about, so the gate sits well
 * clear of both.
 */
export const PROBE_MIN_COSINE = 0.985;

export function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i]! * b[i]!;
    na += a[i]! * a[i]!;
    nb += b[i]! * b[i]!;
  }
  const d = Math.sqrt(na) * Math.sqrt(nb);
  return d > 0 ? dot / d : 0;
}
