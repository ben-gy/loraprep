// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Ben Richardson
// Additional terms under AGPL section 7(b) apply — see ADDITIONAL-TERMS.md.

/**
 * Read an image's true pixel dimensions from its header, without decoding it.
 *
 * This exists to resolve a genuine conflict. Pixel dimensions belong in `metadata.jsonl` and in
 * the report, and they are one of the keeper tie-breaks — but the pipeline deliberately decodes
 * every image STRAIGHT DOWN to a 256x256 working grid, because `createImageBitmap(file, {
 * resizeWidth, resizeHeight })` lets the browser scale during decode and keeps a 12-megapixel
 * photograph from ever existing as a 48 MB bitmap. The resulting ImageBitmap reports 256x256, so
 * the original size is gone.
 *
 * Decoding a second time at full resolution just to read two numbers would double the most
 * expensive step in the tool and reintroduce exactly the memory peak the first decode avoided.
 * Parsing 30 bytes of header does not.
 *
 * Pure, so it is unit-tested against real headers rather than trusted.
 */

export interface Dimensions {
  readonly width: number;
  readonly height: number;
}

/**
 * Bytes needed at the front of the file.
 *
 * JPEG is the reason this is not smaller: the SOF marker carrying the dimensions sits after every
 * APP segment, and an iPhone photo's EXIF block — which contains a full-size embedded JPEG
 * thumbnail — routinely runs past 64 KB on its own.
 */
export const HEADER_BYTES = 256 * 1024;

export function readDimensions(bytes: Uint8Array): Dimensions | null {
  return (
    readPng(bytes) ?? readGif(bytes) ?? readWebp(bytes) ?? readBmp(bytes) ?? readJpeg(bytes) ?? null
  );
}

function u32be(b: Uint8Array, i: number): number {
  return ((b[i]! << 24) | (b[i + 1]! << 16) | (b[i + 2]! << 8) | b[i + 3]!) >>> 0;
}
function u32le(b: Uint8Array, i: number): number {
  return (b[i]! | (b[i + 1]! << 8) | (b[i + 2]! << 16) | (b[i + 3]! << 24)) >>> 0;
}
function u16be(b: Uint8Array, i: number): number {
  return (b[i]! << 8) | b[i + 1]!;
}
function u16le(b: Uint8Array, i: number): number {
  return b[i]! | (b[i + 1]! << 8);
}
function ascii(b: Uint8Array, i: number, n: number): string {
  let s = '';
  for (let k = 0; k < n; k++) s += String.fromCharCode(b[i + k]!);
  return s;
}

/** PNG: the IHDR chunk is always first, at a fixed offset. */
function readPng(b: Uint8Array): Dimensions | null {
  if (b.length < 24) return null;
  if (!(b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47)) return null;
  if (ascii(b, 12, 4) !== 'IHDR') return null;
  return { width: u32be(b, 16), height: u32be(b, 20) };
}

function readGif(b: Uint8Array): Dimensions | null {
  if (b.length < 10 || ascii(b, 0, 3) !== 'GIF') return null;
  return { width: u16le(b, 6), height: u16le(b, 8) };
}

/** WebP has three container variants and they store the size in three different places. */
function readWebp(b: Uint8Array): Dimensions | null {
  if (b.length < 30 || ascii(b, 0, 4) !== 'RIFF' || ascii(b, 8, 4) !== 'WEBP') return null;
  const fourcc = ascii(b, 12, 4);
  if (fourcc === 'VP8 ') {
    // Lossy: a 3-byte start code, then 14-bit width and height, top 2 bits being a scale factor.
    return { width: u16le(b, 26) & 0x3fff, height: u16le(b, 28) & 0x3fff };
  }
  if (fourcc === 'VP8L') {
    // Lossless: 14 bits each, packed across a 32-bit little-endian field after the signature byte.
    const bits = u32le(b, 21);
    return { width: (bits & 0x3fff) + 1, height: ((bits >>> 14) & 0x3fff) + 1 };
  }
  if (fourcc === 'VP8X') {
    // Extended: 24-bit little-endian minus-one values.
    const w = (b[24]! | (b[25]! << 8) | (b[26]! << 16)) + 1;
    const h = (b[27]! | (b[28]! << 8) | (b[29]! << 16)) + 1;
    return { width: w, height: h };
  }
  return null;
}

function readBmp(b: Uint8Array): Dimensions | null {
  if (b.length < 26 || b[0] !== 0x42 || b[1] !== 0x4d) return null;
  // Height is signed: a negative value means a top-down bitmap, and the magnitude is the height.
  const h = u32le(b, 22) | 0;
  return { width: u32le(b, 18) | 0, height: Math.abs(h) };
}

/**
 * JPEG: walk the marker segments to the frame header.
 *
 * The dimensions live in an SOF marker, and there are many of them — SOF0 baseline, SOF2
 * progressive, and the arithmetic-coded and hierarchical variants. Only SOF4 (DHT), SOF8 (JPG),
 * SOFC (DAC) and SOFC..SOFF are not frame headers, which is why they are excluded explicitly
 * rather than by a range test that would misread a progressive photo.
 */
function readJpeg(b: Uint8Array): Dimensions | null {
  if (b.length < 4 || b[0] !== 0xff || b[1] !== 0xd8) return null;
  let i = 2;
  while (i + 9 < b.length) {
    if (b[i] !== 0xff) {
      i++; // Resynchronise rather than give up: fill bytes between segments are legal.
      continue;
    }
    const marker = b[i + 1]!;
    if (marker === 0xff) {
      i++;
      continue;
    }
    // Standalone markers carry no length field.
    if (marker === 0xd8 || (marker >= 0xd0 && marker <= 0xd9) || marker === 0x01) {
      i += 2;
      continue;
    }
    const len = u16be(b, i + 2);
    if (len < 2) return null;
    const isSof =
      marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc;
    if (isSof) return { height: u16be(b, i + 5), width: u16be(b, i + 7) };
    // Start of scan: the entropy-coded data follows and there is no frame header after it.
    if (marker === 0xda) return null;
    i += 2 + len;
  }
  return null;
}
