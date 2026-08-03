// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Ben Richardson
// Additional terms under AGPL section 7(b) apply — see ADDITIONAL-TERMS.md.

import { describe, expect, it } from 'vitest';
import {
  boxDownsample,
  dhash,
  dhashFromGray,
  flatness,
  hamming,
  hashToHex,
  hexToHash,
  toGray,
  varianceOfLaplacian,
} from '../src/core/image.ts';

/**
 * A deterministic pseudo-photograph: smooth gradients plus reproducible "noise".
 *
 * The seed drives the FREQUENCIES as well as the phases. An earlier version varied only the phase,
 * which produced two "different" scenes whose 9x8 gradient structure was almost identical — the
 * fixture, not the hash, was at fault, and it is worth the comment because it is exactly the
 * failure mode dHash has on real data too.
 */
function scene(w: number, h: number, seed: number): Uint8Array {
  const g = new Uint8Array(w * h);
  let s = (seed * 2654435761) >>> 0;
  const fx = 1.5 + (seed % 7) * 1.3;
  const fy = 1.1 + (seed % 5) * 1.7;
  const px = (seed % 11) * 0.57;
  const py = (seed % 13) * 0.41;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      s = (s * 1664525 + 1013904223) >>> 0;
      const base = 118 + 62 * Math.sin((x / w) * fx * Math.PI + px) + 46 * Math.cos((y / h) * fy * Math.PI + py);
      g[y * w + x] = Math.max(0, Math.min(255, Math.round(base + ((s >>> 24) % 9) - 4)));
    }
  }
  return g;
}

function rgbaFrom(gray: Uint8Array): Uint8ClampedArray {
  const out = new Uint8ClampedArray(gray.length * 4);
  for (let i = 0; i < gray.length; i++) {
    out[i * 4] = gray[i]!;
    out[i * 4 + 1] = gray[i]!;
    out[i * 4 + 2] = gray[i]!;
    out[i * 4 + 3] = 255;
  }
  return out;
}

describe('toGray', () => {
  it('uses Rec. 601 luma with PIL rounding', () => {
    // 0.299*255 + 0.587*0 + 0.114*0 + 0.5 = 76.7 -> 76
    // 0.299*255+0.5 = 76.7 -> 76; 0.587*255+0.5 = 150.2 -> 150; 0.114*255+0.5 = 29.6 -> 29.
    const g = toGray(new Uint8Array([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255]));
    expect(Array.from(g)).toEqual([76, 150, 29]);
  });

  it('is exact on pure white and pure black', () => {
    const g = toGray(new Uint8Array([255, 255, 255, 255, 0, 0, 0, 255]));
    expect(Array.from(g)).toEqual([255, 0]);
  });

  it('ignores the alpha channel entirely', () => {
    const opaque = toGray(new Uint8Array([10, 20, 30, 255]));
    const transparent = toGray(new Uint8Array([10, 20, 30, 0]));
    expect(opaque[0]).toBe(transparent[0]);
  });

  it('writes into a supplied buffer', () => {
    const buf = new Uint8Array(2);
    const out = toGray(new Uint8Array([255, 255, 255, 255, 0, 0, 0, 255]), buf);
    expect(out).toBe(buf);
    expect(Array.from(buf)).toEqual([255, 0]);
  });
});

describe('boxDownsample', () => {
  it('averages a uniform image to the same uniform value', () => {
    const src = new Uint8Array(64 * 64).fill(137);
    const out = boxDownsample(src, 64, 64, 9, 8);
    expect(out.length).toBe(72);
    expect(Array.from(out).every((v) => v === 137)).toBe(true);
  });

  it('averages a 2x2 block correctly', () => {
    const src = new Uint8Array([0, 100, 200, 40]);
    const out = boxDownsample(src, 2, 2, 1, 1);
    expect(out[0]).toBe(85); // (0+100+200+40)/4 = 85
  });

  it('is an identity when the target equals the source size', () => {
    const src = scene(9, 8, 3);
    expect(Array.from(boxDownsample(src, 9, 8, 9, 8))).toEqual(Array.from(src));
  });

  it('never divides by zero when upsampling', () => {
    const out = boxDownsample(new Uint8Array([10, 250]), 2, 1, 4, 1);
    expect(Array.from(out).every((v) => Number.isFinite(v))).toBe(true);
  });
});

describe('dhash', () => {
  it('rejects a grid that is not 9x8', () => {
    expect(() => dhashFromGray(new Uint8Array(64))).toThrow(/9x8/);
  });

  it('is all zeroes on a flat image (no pixel is brighter than its right neighbour)', () => {
    expect(dhashFromGray(new Uint8Array(72).fill(50))).toEqual([0, 0]);
  });

  it('is all ones on an ASCENDING ramp — the imagehash polarity is right > left', () => {
    const g = new Uint8Array(72);
    for (let y = 0; y < 8; y++) for (let x = 0; x < 9; x++) g[y * 9 + x] = 20 + x * 20;
    expect(dhashFromGray(g)).toEqual([0xffffffff, 0xffffffff]);
  });

  it('is all zeroes on a descending ramp', () => {
    const g = new Uint8Array(72);
    for (let y = 0; y < 8; y++) for (let x = 0; x < 9; x++) g[y * 9 + x] = 200 - x * 20;
    expect(dhashFromGray(g)).toEqual([0, 0]);
  });

  it('survives a resize — the whole point of a perceptual hash', () => {
    const big = scene(512, 384, 7);
    const small = boxDownsample(big, 512, 384, 200, 150);
    const d = hamming(dhash(big, 512, 384), dhash(small, 200, 150));
    expect(d).toBeLessThanOrEqual(4);
  });

  it('survives a uniform brightness shift', () => {
    const a = scene(256, 256, 11);
    const b = new Uint8Array(a.length);
    for (let i = 0; i < a.length; i++) b[i] = Math.min(255, a[i]! + 18);
    expect(hamming(dhash(a, 256, 256), dhash(b, 256, 256))).toBe(0);
  });

  it('separates two genuinely different scenes', () => {
    const d = hamming(dhash(scene(256, 256, 2), 256, 256), dhash(scene(256, 256, 40), 256, 256));
    expect(d).toBeGreaterThan(10);
  });

  it('is zero distance from itself', () => {
    const h = dhash(scene(128, 128, 5), 128, 128);
    expect(hamming(h, h)).toBe(0);
  });

  it('counts a full 64-bit difference', () => {
    expect(hamming([0, 0], [0xffffffff, 0xffffffff])).toBe(64);
  });

  it('handles the sign bit without going negative', () => {
    expect(hamming([0x80000000, 0], [0, 0])).toBe(1);
  });

  it('round-trips through hex', () => {
    const h = dhash(scene(64, 64, 13), 64, 64);
    expect(hexToHash(hashToHex(h))).toEqual(h);
    expect(hashToHex(h)).toMatch(/^[0-9a-f]{16}$/);
  });

  it('rejects a malformed hex hash', () => {
    expect(() => hexToHash('abc')).toThrow(/64-bit/);
  });
});

describe('varianceOfLaplacian', () => {
  it('is zero on a flat image', () => {
    const { variance, meanAbs } = varianceOfLaplacian(new Uint8Array(32 * 32).fill(128), 32, 32);
    expect(variance).toBe(0);
    expect(meanAbs).toBe(0);
  });

  it('is zero on a linear ramp — a Laplacian annihilates a first-order gradient', () => {
    const g = new Uint8Array(32 * 32);
    for (let y = 0; y < 32; y++) for (let x = 0; x < 32; x++) g[y * 32 + x] = x * 4;
    expect(varianceOfLaplacian(g, 32, 32).variance).toBeLessThan(1e-9);
  });

  it('ranks a blurred copy below its sharp original', () => {
    const sharp = scene(128, 128, 17);
    // Copy first, then blur the interior. Leaving the border at zero would put a 255-step edge
    // around the whole frame and make the "blurred" image score HIGHER — which is what happened.
    const blurred = sharp.slice();
    for (let y = 1; y < 127; y++) {
      for (let x = 1; x < 127; x++) {
        let s = 0;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) s += sharp[(y + dy) * 128 + x + dx]!;
        blurred[y * 128 + x] = (s / 9) | 0;
      }
    }
    const a = varianceOfLaplacian(sharp, 128, 128).variance;
    const b = varianceOfLaplacian(blurred, 128, 128).variance;
    expect(b).toBeLessThan(a);
  });

  it('returns zero rather than NaN on a degenerate size', () => {
    expect(varianceOfLaplacian(new Uint8Array(4), 2, 2)).toEqual({ variance: 0, meanAbs: 0 });
  });

  it('is high on a checkerboard, which is all edge', () => {
    const g = new Uint8Array(32 * 32);
    for (let y = 0; y < 32; y++) for (let x = 0; x < 32; x++) g[y * 32 + x] = (x + y) % 2 ? 255 : 0;
    expect(varianceOfLaplacian(g, 32, 32).variance).toBeGreaterThan(100000);
  });
});

describe('flatness', () => {
  it('is 1 for a single-colour image', () => {
    expect(flatness(new Uint8Array(100).fill(7))).toBe(1);
  });

  it('is high for a UI-like image of a few flat tones', () => {
    const g = new Uint8Array(10000);
    for (let i = 0; i < g.length; i++) g[i] = [244, 43, 216][i % 3]!;
    expect(flatness(g)).toBe(1);
  });

  it('is low for a noisy photographic scene', () => {
    expect(flatness(scene(256, 256, 23))).toBeLessThan(0.3);
  });

  it('never exceeds 1', () => {
    expect(flatness(scene(64, 64, 29))).toBeLessThanOrEqual(1);
  });
});

describe('the RGBA -> hash path end to end', () => {
  it('gives an identical hash for the same pixels arriving as RGBA', () => {
    const g = scene(96, 96, 31);
    const viaRgba = toGray(rgbaFrom(g));
    expect(dhash(viaRgba, 96, 96)).toEqual(dhash(g, 96, 96));
  });
});
