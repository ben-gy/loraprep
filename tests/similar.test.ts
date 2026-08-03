// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Ben Richardson
// Additional terms under AGPL section 7(b) apply — see ADDITIONAL-TERMS.md.

import { describe, expect, it } from 'vitest';
import { describeCosine, findSimilarPairs } from '../src/core/similar.ts';
import { EmbeddingMatrix } from '../src/core/vectors.ts';
import { hexToHash } from '../src/core/image.ts';
import type { ImageRecord } from '../src/core/types.ts';

function rec(id: number, hash = '0000000000000000'): ImageRecord {
  return {
    id,
    path: `p${id}.jpg`,
    name: `p${id}.jpg`,
    bytes: 1000,
    type: 'image/jpeg',
    width: 512,
    height: 512,
    hash: hexToHash(hash),
    sharpness: 50,
    edgeDensity: 5,
    flatness: 0.1,
  };
}

/** A matrix whose row i points at angle a[i] in the plane, so cosines are exactly cos(ai - aj). */
function planar(angles: number[]): EmbeddingMatrix {
  const m = new EmbeddingMatrix(2, angles.length);
  for (const a of angles) m.push([Math.cos(a), Math.sin(a)]);
  return m;
}

const never = (): boolean => false;

describe('findSimilarPairs', () => {
  it('returns pairs above the threshold, most similar first', () => {
    const records = [0, 1, 2].map((i) => rec(i));
    const m = planar([0, 0.05, 0.9]);
    const { pairs, total } = findSimilarPairs(records, m, 0.5, 10, never);
    expect(total).toBe(pairs.length);
    expect(pairs[0]!.cosine).toBeGreaterThan(pairs[1]!.cosine);
    expect(pairs[0]).toMatchObject({ a: 0, b: 1 });
  });

  it('NEVER makes a deletion decision — it only returns pairs', () => {
    const { pairs } = findSimilarPairs([rec(0), rec(1)], planar([0, 0.01]), 0.5, 10, never);
    // The shape of the result is the guarantee: there is no verdict, no keeper and no group here.
    expect(Object.keys(pairs[0]!).sort()).toEqual(['a', 'b', 'cosine', 'hamming']);
  });

  it('drops pairs the perceptual hash already grouped, so the list is only what the model adds', () => {
    const records = [0, 1, 2].map((i) => rec(i));
    const grouped = (a: number, b: number): boolean => (a === 0 && b === 1) || (a === 1 && b === 0);
    const { pairs, total } = findSimilarPairs(records, planar([0, 0.01, 0.02]), 0.5, 10, grouped);
    expect(total).toBe(2);
    expect(pairs.some((p) => p.a === 0 && p.b === 1)).toBe(false);
  });

  it('reports the true total even when the list is capped', () => {
    const records = Array.from({ length: 10 }, (_, i) => rec(i));
    const { pairs, total } = findSimilarPairs(records, planar(Array.from({ length: 10 }, (_, i) => i * 0.001)), 0.5, 3, never);
    expect(pairs).toHaveLength(3);
    expect(total).toBe(45); // 10 choose 2
  });

  it('carries the Hamming distance so a row can say whether the hash agrees', () => {
    const records = [rec(0, 'ffffffffffffffff'), rec(1, '0000000000000000')];
    const { pairs } = findSimilarPairs(records, planar([0, 0]), 0.5, 10, never);
    expect(pairs[0]!.hamming).toBe(64);
  });

  it('returns nothing above an impossible threshold', () => {
    expect(findSimilarPairs([rec(0), rec(1)], planar([0, 0.5]), 1.01, 10, never).pairs).toEqual([]);
  });

  it('handles an empty and a single-image set', () => {
    expect(findSimilarPairs([], new EmbeddingMatrix(2, 1), 0, 10, never).pairs).toEqual([]);
    expect(findSimilarPairs([rec(0)], planar([0]), 0, 10, never).pairs).toEqual([]);
  });

  it('is deterministic — equal scores break on id, not on iteration luck', () => {
    const records = [0, 1, 2, 3].map((i) => rec(i));
    const m = planar([0, 0, 0, 0]);
    const a = findSimilarPairs(records, m, 0.5, 10, never).pairs.map((p) => `${p.a}-${p.b}`);
    const b = findSimilarPairs(records, m, 0.5, 10, never).pairs.map((p) => `${p.a}-${p.b}`);
    expect(b).toEqual(a);
    expect(a[0]).toBe('0-1');
  });
});

describe('describeCosine', () => {
  it('never claims a score proves a duplicate', () => {
    for (const c of [0.99, 0.97, 0.93, 0.8]) {
      expect(describeCosine(c).toLowerCase()).not.toMatch(/\bis a duplicate\b/);
    }
  });

  it('says out loud, at the top of the range, that different photos also score there', () => {
    expect(describeCosine(0.99)).toMatch(/different/);
    expect(describeCosine(0.97)).toMatch(/0\.99/);
  });

  it('covers every band without a gap', () => {
    for (const c of [1, 0.985, 0.984, 0.96, 0.959, 0.9, 0.899, 0.5, 0]) {
      expect(describeCosine(c).length).toBeGreaterThan(10);
    }
  });
});
