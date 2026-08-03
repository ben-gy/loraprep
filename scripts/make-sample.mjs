// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Ben Richardson
// Additional terms under AGPL section 7(b) apply — see ADDITIONAL-TERMS.md.

/**
 * Build public/samples/lora-set.zip — the "Try a sample" dataset.
 *
 * DEV-ONLY. Run it by hand (`node scripts/make-sample.mjs`) and commit the zip. It is deliberately
 * NOT wired into `prebuild`, because it shells out to ImageMagick and a CI runner without `magick`
 * would fail the deploy for a file that never changes.
 *
 * Every image here is PROCEDURALLY GENERATED — plasma, gradients, noise and drawn shapes. Nothing
 * is a photograph and nothing is anyone else's copyrighted work. The interface says so: it would be
 * dishonest to imply the sample shows how the tool behaves on real photos, and a synthetic set is
 * also far more legible as a demo because you can see exactly which frames are meant to group.
 *
 * The set is built to exercise every code path the tool has:
 *
 *   - burst near-duplicates      sub-pixel shift + tiny rotation + a re-encode at lower quality,
 *                               which is what a phone burst actually produces
 *   - an exact duplicate        byte-identical file under a different name (Hamming 0)
 *   - a resized duplicate       the same frame at 62%, which dHash must still catch
 *   - motion blur               a keeper-selection test: the sharpest frame in the group must win
 *   - screenshots               flat UI-looking frames that do not belong in a photo training set
 *   - singletons                frames with no partner at all, which must survive untouched
 */

import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync, mkdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { zipSync } from 'fflate';

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '..');
const work = mkdtempSync(join(tmpdir(), 'loraprep-sample-'));

const SIZE = 512;
const magick = (args) => execFileSync('magick', args, { stdio: ['ignore', 'ignore', 'inherit'] });

/**
 * A deterministic pseudo-photo: a plasma base flattened to luminance, graded toward a single hue,
 * with a soft subject blob and film grain on top.
 *
 * The desaturate-then-tint step matters. Raw `plasma:fractal` is a rainbow, and a rainbow is not a
 * photograph — the point of the sample is to look enough like a real burst that the grouping the
 * tool finds is legible as the grouping you would have wanted.
 */
function subject(name, { seed, tint, shape }) {
  const out = join(work, `${name}.png`);
  magick([
    '-size', `${SIZE}x${SIZE}`,
    'plasma:fractal',
    '-seed', String(seed),
    '-blur', '0x7',
    '-colorspace', 'Gray',
    '-auto-level',
    '-sigmoidal-contrast', '3,50%',
    '-fill', tint, '-tint', '78',
    '-modulate', '104,88,100',
    ...shape,
    '-attenuate', '0.22', '+noise', 'Gaussian',
    '-blur', '0x0.5',
    out,
  ]);
  return out;
}

/** Flat, high-contrast, hard-edged: what a screenshot looks like to any similarity measure. */
function screenshot(name, { bg, bar, rows }) {
  const out = join(work, `${name}.png`);
  const draws = ['-fill', bar, '-draw', `rectangle 0,0 ${SIZE},64`];
  for (let i = 0; i < rows; i++) {
    const y = 100 + i * 46;
    draws.push('-fill', '#d8dde5', '-draw', `roundrectangle 32,${y} ${SIZE - 32},${y + 26} 6,6`);
    draws.push('-fill', '#aab3c0', '-draw', `roundrectangle 32,${y} ${180 + ((i * 53) % 200)},${y + 26} 6,6`);
  }
  magick(['-size', `${SIZE}x${SIZE}`, `xc:${bg}`, ...draws, out]);
  return out;
}

/** A burst sibling: shifted a hair, rotated a hair, re-encoded a notch worse. */
function burst(src, name, { dx, dy, deg, quality, bright }) {
  const out = join(work, `${name}.jpg`);
  magick([
    src,
    '-distort', 'SRT', `${deg}`,
    '-page', `+${dx}+${dy}`, '-background', 'gray40', '-flatten',
    '-modulate', `${bright},100,100`,
    '-quality', String(quality),
    out,
  ]);
  return out;
}

function blurred(src, name, { angle, amount, quality }) {
  const out = join(work, `${name}.jpg`);
  magick([src, '-motion-blur', `0x${amount}+${angle}`, '-quality', String(quality), out]);
  return out;
}

function resized(src, name, { percent, quality }) {
  const out = join(work, `${name}.jpg`);
  magick([src, '-resize', `${percent}%`, '-quality', String(quality), out]);
  return out;
}

function encode(src, name, quality) {
  const out = join(work, `${name}.jpg`);
  magick([src, '-quality', String(quality), out]);
  return out;
}

const SUBJECTS = [
  { key: 'harbour', seed: 11, tint: '#4a6f8f', shape: ['-fill', '#0d2436aa', '-draw', 'ellipse 256,330 190,120 0,360'] },
  { key: 'ridgeline', seed: 23, tint: '#6f7f55', shape: ['-fill', '#22331aaa', '-draw', 'polygon 0,512 150,240 300,400 512,180 512,512'] },
  { key: 'market', seed: 37, tint: '#a3705a', shape: ['-fill', '#5c2417aa', '-draw', 'rectangle 120,150 400,430'] },
  { key: 'terrace', seed: 51, tint: '#8f8f9f', shape: ['-fill', '#232a44aa', '-draw', 'roundrectangle 90,120 420,420 40,40'] },
  { key: 'orchard', seed: 67, tint: '#7f9a63', shape: ['-fill', '#2c4a1eaa', '-draw', 'circle 256,256 256,110'] },
  { key: 'workshop', seed: 83, tint: '#9a8570', shape: ['-fill', '#3d2a1caa', '-draw', 'polygon 60,460 256,90 452,460'] },
  { key: 'shoreline', seed: 97, tint: '#c2b58c', shape: ['-fill', '#5c5230aa', '-draw', 'rectangle 0,300 512,512'] },
  { key: 'atrium', seed: 113, tint: '#8a8296', shape: ['-fill', '#2e2740aa', '-draw', 'ellipse 256,256 210,150 0,360'] },
];

/** [zipEntryName, absolutePathOnDisk] */
const entries = [];
const add = (name, path) => entries.push([name, path]);

let n = 0;
const num = () => String(++n).padStart(3, '0');

for (const s of SUBJECTS) {
  const base = subject(s.key, s);

  // The sharp original — the frame that should win its group.
  const hero = encode(base, `${s.key}-hero`, 92);
  add(`img_${num()}_${s.key}.jpg`, hero);

  // Two or three burst siblings, progressively worse.
  const siblings = s.seed % 3 === 0 ? 3 : 2;
  for (let i = 0; i < siblings; i++) {
    const b = burst(base, `${s.key}-b${i}`, {
      dx: (i + 1) * 2,
      dy: i % 2 === 0 ? 1 : -2,
      deg: (i + 1) * 0.4 * (i % 2 === 0 ? 1 : -1),
      quality: 82 - i * 6,
      bright: 100 + (i % 2 === 0 ? 2 : -3),
    });
    add(`img_${num()}_${s.key}.jpg`, b);
  }
}

// A motion-blurred frame in three of the groups — the keeper test.
for (const key of ['harbour', 'market', 'atrium']) {
  const b = blurred(join(work, `${key}.png`), `${key}-blur`, { angle: 20, amount: 9, quality: 86 });
  add(`img_${num()}_${key}.jpg`, b);
}

// One exact duplicate: byte-identical, different name. Hamming distance 0.
add(`img_${num()}_harbour_copy.jpg`, join(work, 'harbour-hero.jpg'));

// Two resized duplicates — dHash is resolution-independent and must still catch these.
add(`img_${num()}_orchard_small.jpg`, resized(join(work, 'orchard.png'), 'orchard-small', { percent: 62, quality: 88 }));
add(`img_${num()}_terrace_small.jpg`, resized(join(work, 'terrace.png'), 'terrace-small', { percent: 45, quality: 84 }));

// Screenshots: they do not belong in a photo set, and they look nothing like one.
add(`img_${num()}_screen_settings.jpg`, encode(screenshot('screen-a', { bg: '#f4f6f9', bar: '#2b3a4b', rows: 6 }), 'screen-a', 88));
add(`img_${num()}_screen_inbox.jpg`, encode(screenshot('screen-b', { bg: '#ffffff', bar: '#1f5fbf', rows: 7 }), 'screen-b', 88));
add(`img_${num()}_screen_chat.jpg`, encode(screenshot('screen-c', { bg: '#eef1f5', bar: '#3d2b4b', rows: 5 }), 'screen-c', 88));

// Two singletons with no partner anywhere — these must come through untouched.
add(`img_${num()}_lone_dune.jpg`, encode(subject('dune', { seed: 131, tint: '#c9a86a', shape: ['-fill', '#6b4f21aa', '-draw', 'ellipse 256,420 300,140 0,360'] }), 'dune', 90));
add(`img_${num()}_lone_pier.jpg`, encode(subject('pier', { seed: 149, tint: '#5f8296', shape: ['-fill', '#13384aaa', '-draw', 'rectangle 200,100 312,470'] }), 'pier', 90));

const files = {};
for (const [name, path] of entries) files[name] = new Uint8Array(readFileSync(path));

const zip = zipSync(files, { level: 0 }); // JPEGs are already compressed; STORE keeps it honest and fast.
mkdirSync(join(root, 'public', 'samples'), { recursive: true });
writeFileSync(join(root, 'public', 'samples', 'lora-set.zip'), zip);

const bytes = zip.byteLength;
console.log(`[sample] ${entries.length} images, ${(bytes / 1024 / 1024).toFixed(2)} MB -> public/samples/lora-set.zip`);
if (bytes > 3.5 * 1024 * 1024) console.log('[sample] WARNING: over 3.5 MB — lower the JPEG quality or the pixel size.');

// Leave the temp dir behind only if something above threw.
rmSync(work, { recursive: true, force: true });
void readdirSync;
