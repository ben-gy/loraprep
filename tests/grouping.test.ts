// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Ben Richardson
// Additional terms under AGPL section 7(b) apply — see ADDITIONAL-TERMS.md.

import { describe, expect, it } from 'vitest';
import { UnionFind, buildGroups, hashLinks, pickKeeper, type Link } from '../src/core/grouping.ts';
import { DEFAULT_THRESHOLDS, type ImageRecord, type Thresholds } from '../src/core/types.ts';
import { hexToHash } from '../src/core/image.ts';

function rec(id: number, over: Partial<ImageRecord> = {}): ImageRecord {
  return {
    id,
    path: `img_${String(id).padStart(3, '0')}.jpg`,
    name: `img_${String(id).padStart(3, '0')}.jpg`,
    bytes: 100_000,
    type: 'image/jpeg',
    width: 1024,
    height: 768,
    hash: hexToHash('0000000000000000'),
    sharpness: 100,
    edgeDensity: 10,
    flatness: 0.1,
    ...over,
  };
}

describe('UnionFind', () => {
  it('starts with every element in its own set', () => {
    const uf = new UnionFind(5);
    expect(uf.find(0)).toBe(0);
    expect(uf.find(4)).toBe(4);
  });

  it('joins two sets and reports a second join as a no-op', () => {
    const uf = new UnionFind(4);
    expect(uf.union(0, 1)).toBe(true);
    expect(uf.union(0, 1)).toBe(false);
    expect(uf.find(0)).toBe(uf.find(1));
  });

  it('is transitive — the single-linkage property the UI has to disclose', () => {
    const uf = new UnionFind(3);
    uf.union(0, 1);
    uf.union(1, 2);
    expect(uf.find(0)).toBe(uf.find(2));
  });

  it('survives a long chain without a stack overflow', () => {
    const uf = new UnionFind(20000);
    for (let i = 1; i < 20000; i++) uf.union(i - 1, i);
    expect(uf.find(0)).toBe(uf.find(19999));
  });
});

describe('hashLinks', () => {
  it('links identical hashes at any threshold', () => {
    const a = rec(0, { hash: hexToHash('ff00ff00ff00ff00') });
    const b = rec(1, { hash: hexToHash('ff00ff00ff00ff00') });
    expect(hashLinks([a, b], 0)).toEqual([{ a: 0, b: 1, via: 'hash', score: 0 }]);
  });

  it('respects the threshold exactly at the boundary', () => {
    const a = rec(0, { hash: hexToHash('0000000000000000') });
    const b = rec(1, { hash: hexToHash('0000000000000007') }); // three bits
    expect(hashLinks([a, b], 3)).toHaveLength(1);
    expect(hashLinks([a, b], 2)).toHaveLength(0);
  });

  it('produces no self-links and no duplicates', () => {
    const rs = [0, 1, 2].map((i) => rec(i, { hash: hexToHash('1111111111111111') }));
    const links = hashLinks(rs, 0);
    expect(links).toHaveLength(3); // 3 choose 2
    expect(links.every((l) => l.a < l.b)).toBe(true);
  });
});

describe('pickKeeper', () => {
  /** Same pixel count and same compression bucket: only sharpness can decide. */
  const sameFile = (id: number, sharpness: number): ImageRecord =>
    rec(id, { sharpness, bytes: 50_000, width: 512, height: 512 });

  it('picks the sharpest when compression is comparable', () => {
    expect(pickKeeper([sameFile(0, 10), sameFile(1, 90), sameFile(2, 40)]).id).toBe(1);
  });

  it('THE REAL CASE: prefers the least-compressed copy over the one JPEG artefacts made "sharper"', () => {
    // Measured off the bundled harbour frames: one photograph at quality 92, 82 and 76. The
    // Laplacian variance RISES as the file gets worse, so a sharpness-only rule keeps the 14 KB
    // copy and throws away the 51 KB original.
    const m = [
      rec(0, { path: 'hero.jpg', sharpness: 40.3, bytes: 51877, width: 512, height: 512 }),
      rec(1, { path: 'b0.jpg', sharpness: 53.4, bytes: 19529, width: 512, height: 512 }),
      rec(2, { path: 'b1.jpg', sharpness: 73.0, bytes: 14583, width: 512, height: 512 }),
    ];
    expect(pickKeeper(m).path).toBe('hero.jpg');
  });

  it('still rejects a genuinely blurred frame even when it is the biggest file', () => {
    const m = [
      rec(0, { path: 'smeared.jpg', sharpness: 5.1, bytes: 200_000, width: 512, height: 512 }),
      rec(1, { path: 'sharp.jpg', sharpness: 73, bytes: 14_583, width: 512, height: 512 }),
    ];
    expect(pickKeeper(m).path).toBe('sharp.jpg');
  });

  it('rejects a downscaled copy, which loses on sharpness before compression is consulted', () => {
    const m = [
      rec(0, { path: 'full.jpg', sharpness: 63, bytes: 51_920, width: 512, height: 512 }),
      rec(1, { path: 'small.jpg', sharpness: 11, bytes: 10_175, width: 317, height: 317 }),
    ];
    expect(pickKeeper(m).path).toBe('full.jpg');
  });

  it('uses sharpness within a real burst — same camera, same quality, different focus', () => {
    const m = [
      rec(0, { path: 'a.jpg', sharpness: 120, bytes: 2_000_000, width: 4000, height: 3000 }),
      rec(1, { path: 'b.jpg', sharpness: 340, bytes: 2_050_000, width: 4000, height: 3000 }),
      rec(2, { path: 'c.jpg', sharpness: 200, bytes: 1_980_000, width: 4000, height: 3000 }),
    ];
    expect(pickKeeper(m).path).toBe('b.jpg');
  });

  it('ignores compression entirely when any member’s dimensions are unknown', () => {
    // A header the parser could not read must not masquerade as an aggressively compressed file.
    const m = [
      rec(0, { path: 'known.jpg', sharpness: 30, bytes: 900_000, width: 512, height: 512 }),
      rec(1, { path: 'unknown.jpg', sharpness: 90, bytes: 900_000, width: 0, height: 0 }),
    ];
    expect(pickKeeper(m).path).toBe('unknown.jpg');
  });

  it('breaks a full tie on pixel count', () => {
    const m = [
      rec(0, { sharpness: 50, bytes: 50_000, width: 800, height: 600 }),
      rec(1, { sharpness: 50, bytes: 50_000, width: 4000, height: 3000 }),
    ];
    // Same sharpness; the larger image has a far lower bytes-per-pixel, so it loses that tier —
    // which is correct: 50 KB for 12 megapixels is a badly mangled file.
    expect(pickKeeper(m).id).toBe(0);
  });

  it('is deterministic when everything ties, falling back to path order', () => {
    const m = [rec(5, { path: 'z.jpg' }), rec(2, { path: 'a.jpg' })];
    expect(pickKeeper(m).id).toBe(2);
    expect(pickKeeper(m.slice().reverse()).id).toBe(2);
  });

  it('gives the same answer whatever order the members arrive in', () => {
    const m = [
      rec(0, { path: 'a.jpg', sharpness: 40.3, bytes: 51877, width: 512, height: 512 }),
      rec(1, { path: 'b.jpg', sharpness: 53.4, bytes: 19529, width: 512, height: 512 }),
      rec(2, { path: 'c.jpg', sharpness: 73.0, bytes: 14583, width: 512, height: 512 }),
      rec(3, { path: 'd.jpg', sharpness: 5.1, bytes: 14611, width: 512, height: 512 }),
    ];
    const answer = pickKeeper(m).path;
    for (const perm of [[3, 2, 1, 0], [1, 3, 0, 2], [2, 0, 3, 1]]) {
      expect(pickKeeper(perm.map((i) => m[i]!)).path).toBe(answer);
    }
  });

  it('handles a group of one', () => {
    expect(pickKeeper([rec(7)]).id).toBe(7);
  });
});

describe('buildGroups', () => {
  const T: Thresholds = { ...DEFAULT_THRESHOLDS, blurRatio: 0 };

  it('THE INVARIANT: every input image gets exactly one decision', () => {
    const rs = [0, 1, 2, 3, 4].map((i) => rec(i, { sharpness: 10 + i }));
    const links: Link[] = [
      { a: 0, b: 1, via: 'hash', score: 2 },
      { a: 3, b: 4, via: 'embedding', score: 0.97 },
    ];
    const out = buildGroups(rs, links, T);
    expect(out.decisions).toHaveLength(rs.length);
    expect(new Set(out.decisions.map((d) => d.id)).size).toBe(rs.length);
  });

  it('THE INVARIANT: kept and dropped partition the input — nothing vanishes', () => {
    const rs = Array.from({ length: 12 }, (_, i) => rec(i, { sharpness: 100 - i }));
    const links: Link[] = [];
    for (let i = 0; i < 8; i += 2) links.push({ a: i, b: i + 1, via: 'hash', score: 1 });
    const out = buildGroups(rs, links, T);
    const dropped = out.decisions.filter((d) => d.verdict !== 'kept').map((d) => d.id);
    expect([...out.kept, ...dropped].sort((a, b) => a - b)).toEqual(rs.map((r) => r.id));
  });

  it('keeps exactly one image per group', () => {
    const rs = [0, 1, 2].map((i) => rec(i, { sharpness: i * 10 }));
    const out = buildGroups(rs, [
      { a: 0, b: 1, via: 'hash', score: 1 },
      { a: 1, b: 2, via: 'hash', score: 1 },
    ], T);
    expect(out.groups).toHaveLength(1);
    expect(out.kept).toEqual([2]); // the sharpest
    expect(out.groups[0]!.members).toEqual([0, 1, 2]);
  });

  it('leaves an unlinked image alone as a group of one', () => {
    const out = buildGroups([rec(0), rec(1)], [], T);
    expect(out.groups).toHaveLength(2);
    expect(out.kept).toEqual([0, 1]);
  });

  it('names the file each duplicate was judged against', () => {
    const rs = [rec(0, { sharpness: 5, path: 'dim.jpg' }), rec(1, { sharpness: 500, path: 'sharp.jpg' })];
    const out = buildGroups(rs, [{ a: 0, b: 1, via: 'hash', score: 3 }], T);
    const dropped = out.decisions.find((d) => d.id === 0)!;
    expect(dropped.verdict).toBe('duplicate');
    expect(dropped.against).toBe(1);
    expect(dropped.reason).toContain('sharp.jpg');
    expect(dropped.reason).toContain('hamming');
  });

  it('records how a group was joined', () => {
    const rs = [rec(0), rec(1), rec(2, { sharpness: 999 })];
    const out = buildGroups(rs, [
      { a: 0, b: 1, via: 'hash', score: 1 },
      { a: 1, b: 2, via: 'embedding', score: 0.99 },
    ], T);
    expect(out.groups[0]!.via).toBe('both');
  });

  it('excludes flat frames only when asked, and never silently', () => {
    const rs = [rec(0, { flatness: 0.9 }), rec(1, { flatness: 0.05, sharpness: 5 })];
    const off = buildGroups(rs, [], T);
    expect(off.kept).toEqual([0, 1]);

    const on = buildGroups(rs, [], { ...T, excludeFlat: true });
    expect(on.kept).toEqual([1]);
    const d = on.decisions.find((x) => x.id === 0)!;
    expect(d.verdict).toBe('excluded');
    expect(d.reason).toContain('screenshot');
  });

  it('never marks a group keeper as blurred — being the keeper already means being sharpest', () => {
    const rs = [rec(0, { sharpness: 0.1 }), rec(1, { sharpness: 0.2 })];
    const out = buildGroups(rs, [{ a: 0, b: 1, via: 'hash', score: 0 }], DEFAULT_THRESHOLDS);
    expect(out.decisions.find((d) => d.id === 1)!.verdict).toBe('kept');
  });

  it('does drop a lone frame with no edge energy at all', () => {
    const out = buildGroups([rec(0, { sharpness: 0.4 })], [], DEFAULT_THRESHOLDS);
    expect(out.decisions[0]!.verdict).toBe('blurred');
    expect(out.kept).toEqual([]);
  });

  it('is order-independent: shuffling the links gives the identical result', () => {
    const rs = Array.from({ length: 9 }, (_, i) => rec(i, { sharpness: (i * 37) % 100 }));
    const links: Link[] = [
      { a: 0, b: 3, via: 'hash', score: 1 },
      { a: 3, b: 6, via: 'hash', score: 2 },
      { a: 1, b: 4, via: 'embedding', score: 0.98 },
      { a: 7, b: 8, via: 'hash', score: 0 },
    ];
    const a = buildGroups(rs, links, T);
    const b = buildGroups(rs, links.slice().reverse(), T);
    expect(b.kept).toEqual(a.kept);
    expect(b.groups.map((g) => g.members)).toEqual(a.groups.map((g) => g.members));
  });

  it('ignores a link naming an image that is not in the set', () => {
    const out = buildGroups([rec(0), rec(1)], [{ a: 0, b: 99, via: 'hash', score: 1 }], T);
    expect(out.groups).toHaveLength(2);
  });

  it('handles an empty input', () => {
    const out = buildGroups([], [], T);
    expect(out.groups).toEqual([]);
    expect(out.decisions).toEqual([]);
    expect(out.kept).toEqual([]);
  });
});
