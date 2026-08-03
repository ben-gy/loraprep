// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Ben Richardson
// Additional terms under AGPL section 7(b) apply — see ADDITIONAL-TERMS.md.

import { describe, expect, it } from 'vitest';
import { EmbeddingMatrix, pairsAboveCosine } from '../src/core/vectors.ts';

describe('EmbeddingMatrix', () => {
  it('normalises on push, so similarity is a dot product', () => {
    const m = new EmbeddingMatrix(3, 2);
    m.push([3, 0, 0]);
    m.push([100, 0, 0]);
    expect(m.similarity(0, 1)).toBeCloseTo(1, 6);
  });

  it('gives 0 for orthogonal vectors and -1 for opposite ones', () => {
    const m = new EmbeddingMatrix(2, 3);
    m.push([1, 0]);
    m.push([0, 1]);
    m.push([-1, 0]);
    expect(m.similarity(0, 1)).toBeCloseTo(0, 6);
    expect(m.similarity(0, 2)).toBeCloseTo(-1, 6);
  });

  it('rejects a vector of the wrong length rather than storing garbage', () => {
    const m = new EmbeddingMatrix(4, 1);
    expect(() => m.push([1, 2, 3])).toThrow(/4 dims/);
  });

  it('stores a zero vector as zeroes instead of NaN', () => {
    const m = new EmbeddingMatrix(3, 2);
    m.push([0, 0, 0]);
    m.push([1, 0, 0]);
    expect(m.similarity(0, 1)).toBe(0);
    expect(Number.isNaN(m.similarity(0, 0))).toBe(false);
  });

  it('grows past its initial capacity without losing earlier rows', () => {
    const m = new EmbeddingMatrix(2, 1);
    for (let i = 0; i < 50; i++) m.push([i + 1, 0]);
    expect(m.size).toBe(50);
    expect(m.similarity(0, 49)).toBeCloseTo(1, 6);
  });

  it('exports exactly size * dim float32s', () => {
    const m = new EmbeddingMatrix(4, 1);
    m.push([1, 0, 0, 0]);
    m.push([0, 1, 0, 0]);
    m.push([0, 0, 1, 0]);
    const bytes = m.toBytes();
    expect(bytes.byteLength).toBe(3 * 4 * 4);
    const f = new Float32Array(bytes.buffer, bytes.byteOffset, 12);
    expect(Array.from(f.slice(0, 4))).toEqual([1, 0, 0, 0]);
  });

  it('exports a buffer that is unaffected by a later push', () => {
    const m = new EmbeddingMatrix(2, 1);
    m.push([1, 0]);
    const bytes = m.toBytes();
    m.push([0, 1]);
    expect(bytes.byteLength).toBe(8);
  });

  it('reports a view sized to the contents', () => {
    const m = new EmbeddingMatrix(8, 64);
    m.push(new Float32Array(8).fill(1));
    expect(m.view().length).toBe(8);
  });
});

describe('pairsAboveCosine', () => {
  it('finds every pair above the threshold, and no self-pairs', () => {
    const m = new EmbeddingMatrix(2, 4);
    m.push([1, 0]);
    m.push([0.999, 0.045]);
    m.push([0, 1]);
    m.push([0.998, 0.063]);
    const found: Array<[number, number]> = [];
    pairsAboveCosine(m, 0.99, (a, b) => found.push([a, b]));
    expect(found).toEqual([
      [0, 1],
      [0, 3],
      [1, 3],
    ]);
  });

  it('emits each pair once, with a < b', () => {
    const m = new EmbeddingMatrix(1, 5);
    for (let i = 0; i < 5; i++) m.push([1]);
    let n = 0;
    pairsAboveCosine(m, 0.5, (a, b) => {
      expect(a).toBeLessThan(b);
      n++;
    });
    expect(n).toBe(10); // 5 choose 2
  });

  it('finds nothing when the threshold is above 1', () => {
    const m = new EmbeddingMatrix(2, 2);
    m.push([1, 0]);
    m.push([1, 0]);
    let n = 0;
    pairsAboveCosine(m, 1.0001, () => n++);
    expect(n).toBe(0);
  });

  it('handles zero and one row without dividing by zero', () => {
    const empty = new EmbeddingMatrix(4, 1);
    let n = 0;
    pairsAboveCosine(empty, 0, () => n++);
    expect(n).toBe(0);
    empty.push([1, 0, 0, 0]);
    pairsAboveCosine(empty, 0, () => n++);
    expect(n).toBe(0);
  });

  it('reports progress that ends at the row count', () => {
    const m = new EmbeddingMatrix(2, 100);
    for (let i = 0; i < 100; i++) m.push([Math.cos(i), Math.sin(i)]);
    const seen: number[] = [];
    pairsAboveCosine(m, 0.99, () => {}, (done, total) => {
      expect(total).toBe(100);
      seen.push(done);
    });
    expect(seen.at(-1)).toBe(100);
  });
});
