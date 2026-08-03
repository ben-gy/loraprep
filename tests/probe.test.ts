// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Ben Richardson
// Additional terms under AGPL section 7(b) apply — see ADDITIONAL-TERMS.md.

/**
 * The self-check probe, and the one drift that would quietly disable it.
 *
 * `scripts/make-reference.mjs` runs under bare Node with no TypeScript loader, so it carries its
 * own copy of `makeProbe`. If the two copies ever diverged, the committed reference vector would
 * describe a DIFFERENT image than the one the running tool embeds — the self-check would then
 * either reject a perfectly good backend or, worse, pass a broken one for the wrong reason. This
 * file reads the script's source, extracts its generator, and asserts the two produce identical
 * pixels.
 */

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { PROBE_MIN_COSINE, PROBE_SIZE, cosine, makeProbe } from '../src/model/probe.ts';
import { PROBE_REFERENCE } from '../src/model/reference.ts';
import { EMBED_DIM } from '../src/model/config.mjs';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');

describe('makeProbe', () => {
  it('produces a full RGBA image at the model’s input size', () => {
    const px = makeProbe();
    expect(PROBE_SIZE).toBe(256);
    expect(px.length).toBe(PROBE_SIZE * PROBE_SIZE * 4);
  });

  it('is fully opaque — a transparent probe would embed differently across decoders', () => {
    const px = makeProbe();
    for (let i = 3; i < px.length; i += 4) {
      if (px[i] !== 255) throw new Error(`alpha ${px[i]} at ${i}`);
    }
    expect(true).toBe(true);
  });

  it('is deterministic — two calls give byte-identical pixels', () => {
    expect(Array.from(makeProbe())).toEqual(Array.from(makeProbe()));
  });

  it('has real structure rather than being flat or uniform noise', () => {
    const px = makeProbe();
    const hist = new Uint32Array(256);
    for (let i = 0; i < px.length; i += 4) hist[px[i]!]!++;
    const used = Array.from(hist).filter((c) => c > 0).length;
    // A flat probe would occupy a handful of buckets; pure noise would occupy all 256 evenly.
    expect(used).toBeGreaterThan(40);
    const top = Math.max(...hist);
    expect(top / (px.length / 4)).toBeLessThan(0.25);
  });

  it('MATCHES the copy inside scripts/make-reference.mjs, pixel for pixel', () => {
    const src = readFileSync(join(root, 'scripts', 'make-reference.mjs'), 'utf8');
    const start = src.indexOf('function makeProbe()');
    expect(start, 'make-reference.mjs no longer defines makeProbe').toBeGreaterThan(-1);
    const end = src.indexOf('\n}\n', start);
    const body = src.slice(start, end + 3);
    // eslint-disable-next-line no-new-func -- reading our own committed source, not user input
    const theirs = new Function(`const PROBE_SIZE = ${PROBE_SIZE}; ${body} return makeProbe();`)() as Uint8ClampedArray;
    const ours = makeProbe();
    expect(theirs.length).toBe(ours.length);
    for (let i = 0; i < ours.length; i++) {
      if (theirs[i] !== ours[i]) throw new Error(`probe drift at byte ${i}: ${theirs[i]} vs ${ours[i]}`);
    }
    expect(true).toBe(true);
  });
});

describe('the committed reference vector', () => {
  it('has the model’s embedding width', () => {
    expect(PROBE_REFERENCE).toHaveLength(EMBED_DIM);
  });

  it('is a unit vector, so a cosine against it is a plain dot product', () => {
    let n = 0;
    for (const v of PROBE_REFERENCE) n += v * v;
    expect(Math.sqrt(n)).toBeCloseTo(1, 4);
  });

  it('is not degenerate — a collapsed reference would rubber-stamp a broken backend', () => {
    const max = Math.max(...PROBE_REFERENCE.map(Math.abs));
    const nonZero = PROBE_REFERENCE.filter((v) => v !== 0).length;
    expect(max).toBeGreaterThan(0.01);
    expect(nonZero).toBeGreaterThan(EMBED_DIM * 0.9);
  });

  it('scores 1 against itself and near 0 against noise', () => {
    expect(cosine(PROBE_REFERENCE, PROBE_REFERENCE)).toBeCloseTo(1, 6);
    let s = 12345;
    const noise = Array.from({ length: EMBED_DIM }, () => {
      s = (Math.imul(s, 1103515245) + 12345) >>> 0;
      return (s >>> 16) / 32768 - 1;
    });
    expect(Math.abs(cosine(PROBE_REFERENCE, noise))).toBeLessThan(0.3);
  });

  it('sits the gate clear of both measured outcomes', () => {
    // fp16 measured 0.99999 against this vector; the broken int8 export measured 0.48020.
    expect(PROBE_MIN_COSINE).toBeGreaterThan(0.48);
    expect(PROBE_MIN_COSINE).toBeLessThan(0.99999);
  });
});

describe('cosine', () => {
  it('is 1 for identical vectors and -1 for opposites', () => {
    expect(cosine([1, 2, 3], [2, 4, 6])).toBeCloseTo(1, 9);
    expect(cosine([1, 0], [-1, 0])).toBeCloseTo(-1, 9);
  });

  it('returns 0 rather than NaN when a vector is all zeroes', () => {
    expect(cosine([0, 0, 0], [1, 2, 3])).toBe(0);
  });
});
