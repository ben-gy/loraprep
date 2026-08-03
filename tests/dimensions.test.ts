// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Ben Richardson
// Additional terms under AGPL section 7(b) apply — see ADDITIONAL-TERMS.md.

/**
 * Real headers, not synthetic ones.
 *
 * The fixtures are produced by ImageMagick at build time into a temp directory and read as bytes,
 * so the parser is tested against files a browser would actually be handed — including a
 * progressive JPEG (whose dimensions sit behind an SOF2 marker) and an EXIF-laden JPEG (whose SOF
 * sits behind a large APP1 segment). A hand-written byte array would only ever prove the parser
 * agrees with my own idea of the format.
 */

import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, describe, expect, it } from 'vitest';
import { readDimensions } from '../src/core/dimensions.ts';

let magick = true;
try {
  execFileSync('magick', ['-version'], { stdio: 'ignore' });
} catch {
  magick = false;
}

const dir = mkdtempSync(join(tmpdir(), 'loraprep-dims-'));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

function make(name: string, args: string[]): Uint8Array | null {
  if (!magick) return null;
  const out = join(dir, name);
  execFileSync('magick', [...args, out], { stdio: 'ignore' });
  return existsSync(out) ? new Uint8Array(readFileSync(out)) : null;
}

const D = describe.skipIf(!magick);

D('readDimensions on real files', () => {
  it('reads a baseline JPEG', () => {
    const b = make('a.jpg', ['-size', '640x481', 'gradient:red-blue']);
    expect(readDimensions(b!)).toEqual({ width: 640, height: 481 });
  });

  it('reads a PROGRESSIVE JPEG, whose size sits behind an SOF2 marker', () => {
    const b = make('p.jpg', ['-size', '333x777', 'plasma:', '-interlace', 'Plane']);
    expect(readDimensions(b!)).toEqual({ width: 333, height: 777 });
  });

  it('reads a JPEG carrying a large EXIF block ahead of the frame header', () => {
    const b = make('e.jpg', [
      '-size', '1200x900', 'plasma:',
      '-set', 'exif:UserComment', 'x'.repeat(20000),
      '-quality', '85',
    ]);
    expect(readDimensions(b!)).toEqual({ width: 1200, height: 900 });
  });

  it('reads a PNG', () => {
    const b = make('a.png', ['-size', '129x257', 'xc:teal']);
    expect(readDimensions(b!)).toEqual({ width: 129, height: 257 });
  });

  it('reads an interlaced PNG', () => {
    const b = make('i.png', ['-size', '64x48', 'plasma:', '-interlace', 'PNG']);
    expect(readDimensions(b!)).toEqual({ width: 64, height: 48 });
  });

  it('reads a lossy WebP', () => {
    const b = make('l.webp', ['-size', '200x150', 'plasma:', '-quality', '70']);
    expect(readDimensions(b!)).toEqual({ width: 200, height: 150 });
  });

  it('reads a lossless WebP', () => {
    const b = make('ll.webp', ['-size', '96x72', 'xc:orange', '-define', 'webp:lossless=true']);
    expect(readDimensions(b!)).toEqual({ width: 96, height: 72 });
  });

  it('reads a GIF', () => {
    const b = make('a.gif', ['-size', '80x40', 'xc:purple']);
    expect(readDimensions(b!)).toEqual({ width: 80, height: 40 });
  });

  it('reads a BMP', () => {
    const b = make('a.bmp', ['-size', '77x33', 'xc:navy']);
    expect(readDimensions(b!)).toEqual({ width: 77, height: 33 });
  });

  it('reads only the first 256 KB, which is what the worker actually passes it', () => {
    const b = make('big.jpg', ['-size', '4000x3000', 'plasma:', '-quality', '92']);
    expect(readDimensions(b!.subarray(0, 256 * 1024))).toEqual({ width: 4000, height: 3000 });
  });

  it('agrees with ImageMagick on a portrait image (width and height not transposed)', () => {
    const b = make('port.jpg', ['-size', '300x900', 'gradient:black-white']);
    const d = readDimensions(b!)!;
    expect(d.width).toBeLessThan(d.height);
  });
});

describe('readDimensions on malformed input', () => {
  it('returns null rather than throwing on empty input', () => {
    expect(readDimensions(new Uint8Array(0))).toBeNull();
  });

  it('returns null on random bytes', () => {
    const b = new Uint8Array(512);
    for (let i = 0; i < b.length; i++) b[i] = (i * 37) & 0xff;
    expect(readDimensions(b)).toBeNull();
  });

  it('returns null on a truncated JPEG with no frame header', () => {
    expect(readDimensions(new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10]))).toBeNull();
  });

  it('returns null rather than looping forever on a zero-length segment', () => {
    expect(readDimensions(new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x00, 0, 0, 0, 0]))).toBeNull();
  });

  it('handles a BMP with a negative (top-down) height', () => {
    const b = new Uint8Array(30);
    b[0] = 0x42;
    b[1] = 0x4d;
    new DataView(b.buffer).setUint32(18, 100, true);
    new DataView(b.buffer).setInt32(22, -50, true);
    expect(readDimensions(b)).toEqual({ width: 100, height: 50 });
  });
});
