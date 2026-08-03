// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Ben Richardson
// Additional terms under AGPL section 7(b) apply — see ADDITIONAL-TERMS.md.

/**
 * @vitest-environment node
 *
 * Node's Blob, not jsdom's. jsdom implements `Blob` WITHOUT `arrayBuffer()`, which every browser
 * has had since 2019 and which the ZIP writer relies on to stream a photograph in slices. Running
 * this file under jsdom would fail on an absence that does not exist in any real target, and
 * "add a fallback so the test passes" would be shipping dead code to satisfy a test double.
 */

import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { unzipSync } from 'fflate';
import {
  ZIP_MAX_BYTES,
  ZIP_MAX_ENTRIES,
  ZipTooBigError,
  memorySink,
  writeZip,
  type ZipEntry,
} from '../src/io/zipwriter.ts';

/**
 * A sink that keeps the raw chunks.
 *
 * Deliberately not `memorySink` plus `blob().arrayBuffer()`: jsdom's `Blob` has no
 * `arrayBuffer()`, so that route passes or fails depending on whether jsdom happens to be loaded
 * for the run — which is exactly the kind of test that goes green alone and red in CI. Collecting
 * the chunks tests the bytes writeZip actually produced, with no Blob in the path at all.
 */
function collect(): { sink: { write(c: Uint8Array): Promise<void>; close(): Promise<void>; abort(): Promise<void> }; bytes: () => Promise<Uint8Array> } {
  const chunks: Uint8Array[] = [];
  return {
    sink: {
      async write(c) {
        chunks.push(new Uint8Array(c));
      },
      async close() {},
      async abort() {},
    },
    bytes: async () => {
      let n = 0;
      for (const c of chunks) n += c.length;
      const out = new Uint8Array(n);
      let off = 0;
      for (const c of chunks) {
        out.set(c, off);
        off += c.length;
      }
      return out;
    },
  };
}

const enc = (s: string): Uint8Array => new TextEncoder().encode(s);

describe('writeZip', () => {
  it('produces an archive fflate itself can read back', async () => {
    const { sink, bytes } = collect();
    const entries: ZipEntry[] = [
      { name: 'a.txt', data: enc('hello') },
      { name: 'dir/b.txt', data: enc('world') },
    ];
    await writeZip(sink, entries, { entryCount: 2, payloadBytes: 10 });
    const out = unzipSync(await bytes());
    expect(Object.keys(out).sort()).toEqual(['a.txt', 'dir/b.txt']);
    expect(new TextDecoder().decode(out['a.txt']!)).toBe('hello');
    expect(new TextDecoder().decode(out['dir/b.txt']!)).toBe('world');
  });

  it('stores rather than deflates — method 0 in every local header', async () => {
    const { sink, bytes } = collect();
    await writeZip(sink, [{ name: 'x.bin', data: new Uint8Array(4096) }], {
      entryCount: 1,
      payloadBytes: 4096,
    });
    const b = await bytes();
    // Local file header: signature at 0, compression method is the 16-bit LE field at offset 8.
    expect(b[0]).toBe(0x50);
    expect(b[1]).toBe(0x4b);
    expect(b[8]! | (b[9]! << 8)).toBe(0);
  });

  it('round-trips binary content byte for byte', async () => {
    const payload = new Uint8Array(9001);
    for (let i = 0; i < payload.length; i++) payload[i] = (i * 31 + 7) & 0xff;
    const { sink, bytes } = collect();
    await writeZip(sink, [{ name: 'p.bin', data: payload }], { entryCount: 1, payloadBytes: payload.length });
    expect(Array.from(unzipSync(await bytes())['p.bin']!)).toEqual(Array.from(payload));
  });

  it('streams a Blob in slices and reassembles it exactly', async () => {
    const big = new Uint8Array(5 * 1024 * 1024 + 123);
    for (let i = 0; i < big.length; i += 997) big[i] = i & 0xff;
    const { sink, bytes } = collect();
    await writeZip(sink, [{ name: 'big.bin', data: new Blob([big]) }], {
      entryCount: 1,
      payloadBytes: big.length,
    });
    const out = unzipSync(await bytes())['big.bin']!;
    expect(out.length).toBe(big.length);
    expect(out[997]).toBe(big[997]);
    expect(out[big.length - 1]).toBe(big[big.length - 1]);
  });

  it('handles a zero-byte entry, which never enters the slice loop', async () => {
    const { sink, bytes } = collect();
    await writeZip(sink, [{ name: 'empty.txt', data: new Blob([]) }], { entryCount: 1, payloadBytes: 0 });
    expect(unzipSync(await bytes())['empty.txt']!.length).toBe(0);
  });

  it('handles an empty archive', async () => {
    const { sink, bytes } = collect();
    await writeZip(sink, [], { entryCount: 0, payloadBytes: 0 });
    expect(Object.keys(unzipSync(await bytes()))).toEqual([]);
  });

  it('accepts an async iterable so entries can be produced lazily', async () => {
    async function* gen(): AsyncGenerator<ZipEntry> {
      for (let i = 0; i < 5; i++) yield { name: `f${i}.txt`, data: enc(String(i)) };
    }
    const { sink, bytes } = collect();
    await writeZip(sink, gen(), { entryCount: 5, payloadBytes: 5 });
    expect(Object.keys(unzipSync(await bytes()))).toHaveLength(5);
  });

  it('REFUSES above 4 GiB rather than writing a silently corrupt archive', async () => {
    const { sink } = collect();
    await expect(
      writeZip(sink, [], { entryCount: 1, payloadBytes: ZIP_MAX_BYTES + 1 }),
    ).rejects.toThrow(ZipTooBigError);
  });

  it('REFUSES above the 16-bit entry count', async () => {
    const { sink } = collect();
    await expect(
      writeZip(sink, [], { entryCount: ZIP_MAX_ENTRIES + 1, payloadBytes: 10 }),
    ).rejects.toThrow(/16 bits/);
  });

  it('explains the size refusal in the message rather than throwing a bare error', async () => {
    const { sink } = collect();
    await expect(
      writeZip(sink, [], { entryCount: 1, payloadBytes: 5e9 }),
    ).rejects.toThrow(/ZIP64/);
  });

  it('reports progress once per entry, ending at the total', async () => {
    const seen: number[] = [];
    const { sink } = collect();
    await writeZip(
      sink,
      [
        { name: 'a', data: enc('1') },
        { name: 'b', data: enc('2') },
        { name: 'c', data: enc('3') },
      ],
      { entryCount: 3, payloadBytes: 3, onProgress: (done) => seen.push(done) },
    );
    expect(seen).toEqual([1, 2, 3]);
  });

  it('aborts the sink when an entry source fails, rather than leaving a half file', async () => {
    let aborted = false;
    const sink = {
      write: async () => {},
      close: async () => {},
      abort: async () => {
        aborted = true;
      },
    };
    async function* boom(): AsyncGenerator<ZipEntry> {
      yield { name: 'ok.txt', data: enc('fine') };
      throw new Error('disk went away');
    }
    await expect(writeZip(sink, boom(), { entryCount: 2, payloadBytes: 4 })).rejects.toThrow('disk went away');
    expect(aborted).toBe(true);
  });

  it('memorySink refuses past its cap instead of dying at the end', async () => {
    const sink = memorySink(1024);
    await expect(
      writeZip(sink, [{ name: 'x', data: new Uint8Array(4096) }], { entryCount: 1, payloadBytes: 4096 }),
    ).rejects.toThrow(/File System Access/);
  });

  it('produces an archive the SYSTEM unzip accepts', async () => {
    // Not redundant with the fflate round-trip above. The streaming writer emits entries with a
    // data descriptor — bit 3 of the general-purpose flag, sizes written AFTER the payload rather
    // than in the local header — so the local headers all say zero bytes. fflate reads its own
    // output happily either way; a real extractor is the thing that decides whether the file the
    // user downloads actually opens.
    let unzip = true;
    try {
      execFileSync('unzip', ['-v'], { stdio: 'ignore' });
    } catch {
      unzip = false;
    }
    if (!unzip) return;

    const dir = mkdtempSync(join(tmpdir(), 'loraprep-zip-'));
    try {
      const { sink, bytes } = collect();
      await writeZip(
        sink,
        [
          { name: 'README.md', data: enc('# hello\n') },
          { name: 'images/10_concept/a.jpg', data: new Blob([new Uint8Array(70_000).fill(7)]) },
          { name: 'images/10_concept/a.txt', data: enc('a photo of sks\n') },
          { name: 'dedup-report.csv', data: enc('a,b\r\n1,2\r\n') },
        ],
        { entryCount: 4, payloadBytes: 70_030 },
      );
      const file = join(dir, 'out.zip');
      writeFileSync(file, await bytes());

      const test = execFileSync('unzip', ['-t', file], { encoding: 'utf8' });
      expect(test).toContain('No errors detected');

      execFileSync('unzip', ['-q', file, '-d', join(dir, 'x')]);
      expect(readFileSync(join(dir, 'x', 'README.md'), 'utf8')).toBe('# hello\n');
      expect(readFileSync(join(dir, 'x', 'images', '10_concept', 'a.txt'), 'utf8')).toBe('a photo of sks\n');
      expect(readFileSync(join(dir, 'x', 'images', '10_concept', 'a.jpg')).length).toBe(70_000);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('copies chunks out of fflate’s reused buffer', async () => {
    // 40 entries is enough for fflate to hand the same output buffer back more than once; if the
    // sink retained the view rather than a copy, earlier entries would be corrupted.
    const entries: ZipEntry[] = Array.from({ length: 40 }, (_, i) => ({
      name: `f${i}.txt`,
      data: enc(`content-${i}-${'x'.repeat(i)}`),
    }));
    const { sink, bytes } = collect();
    await writeZip(sink, entries, { entryCount: 40, payloadBytes: 4000 });
    const out = unzipSync(await bytes());
    for (let i = 0; i < 40; i++) {
      expect(new TextDecoder().decode(out[`f${i}.txt`]!)).toBe(`content-${i}-${'x'.repeat(i)}`);
    }
  });
});
