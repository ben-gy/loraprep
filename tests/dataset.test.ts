// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Ben Richardson
// Additional terms under AGPL section 7(b) apply — see ADDITIONAL-TERMS.md.

import { describe, expect, it } from 'vitest';
import {
  captionBytes,
  captionText,
  csvField,
  datasetToml,
  embeddingManifest,
  metadataLine,
  planExport,
  reportCsv,
  REPORT_HEADER,
} from '../src/core/dataset.ts';
import { assignExportNames, conceptDirName, safeSegment, splitExtension } from '../src/core/naming.ts';
import { buildGroups } from '../src/core/grouping.ts';
import { DEFAULT_THRESHOLDS, type ImageRecord } from '../src/core/types.ts';
import { hexToHash } from '../src/core/image.ts';

function rec(id: number, path: string, over: Partial<ImageRecord> = {}): ImageRecord {
  return {
    id,
    path,
    name: path.split('/').pop()!,
    bytes: 1000 + id,
    type: 'image/jpeg',
    width: 1024,
    height: 768,
    hash: hexToHash('00000000000000ff'),
    sharpness: 100 - id,
    edgeDensity: 5,
    flatness: 0.1,
    ...over,
  };
}

describe('safeSegment', () => {
  it('neutralises a directory traversal — the Zip Slip case', () => {
    expect(safeSegment('../../etc/passwd')).not.toContain('..');
    expect(safeSegment('../../etc/passwd')).not.toContain('/');
  });

  it('strips a bare .. entirely', () => {
    expect(safeSegment('..')).toBe('image');
  });

  it('neutralises a Windows absolute path', () => {
    const s = safeSegment('C:\\Windows\\System32\\evil.jpg');
    expect(s).not.toContain('\\');
    expect(s).not.toContain(':');
  });

  it('escapes a Windows reserved device name', () => {
    expect(safeSegment('CON.jpg')).toBe('_CON.jpg');
    expect(safeSegment('nul')).toBe('_nul');
  });

  it('removes control characters', () => {
    expect(safeSegment('a\u0000b\u001fc.jpg')).toBe('abc.jpg');
  });

  it('drops trailing dots and spaces, which Windows silently discards', () => {
    expect(safeSegment('photo.jpg. ')).toBe('photo.jpg');
  });

  it('leaves an ordinary name completely alone', () => {
    expect(safeSegment('IMG_2024-08-01 (2).jpeg')).toBe('IMG_2024-08-01 (2).jpeg');
  });

  it('keeps non-ASCII names, which are not a security problem', () => {
    expect(safeSegment('фото.jpg')).toBe('фото.jpg');
  });

  it('truncates an absurdly long name but keeps the extension', () => {
    const s = safeSegment('x'.repeat(400) + '.jpg');
    expect(s.length).toBeLessThanOrEqual(96);
    expect(s.endsWith('.jpg')).toBe(true);
  });

  it('never returns an empty string', () => {
    expect(safeSegment('///')).not.toBe('');
    expect(safeSegment('')).toBe('image');
  });
});

describe('splitExtension', () => {
  it('splits a normal name', () => {
    expect(splitExtension('a.JPG')).toEqual({ stem: 'a', ext: 'jpg' });
  });
  it('does not treat a dotted date as an extension', () => {
    expect(splitExtension('IMG 2024.03.11 dinner')).toEqual({ stem: 'IMG 2024.03.11 dinner', ext: '' });
  });
  it('leaves a dotfile alone', () => {
    expect(splitExtension('.hidden')).toEqual({ stem: '.hidden', ext: '' });
  });
  it('handles a trailing dot', () => {
    expect(splitExtension('a.')).toEqual({ stem: 'a.', ext: '' });
  });
});

describe('conceptDirName', () => {
  it('produces the kohya form', () => {
    expect(conceptDirName(10, 'myconcept')).toBe('10_myconcept');
  });

  it('turns spaces into underscores rather than leaving a name sd-scripts mis-splits', () => {
    expect(conceptDirName(20, 'black mamba')).toBe('20_black_mamba');
  });

  it('always starts with an integer, or sd-scripts skips the folder entirely', () => {
    expect(conceptDirName(0, 'x')).toMatch(/^1_/);
    expect(conceptDirName(Number.NaN, 'x')).toMatch(/^1_/);
    expect(conceptDirName(-4, 'x')).toMatch(/^1_/);
  });

  it('falls back to a usable token when the concept is empty or all punctuation', () => {
    expect(conceptDirName(5, '')).toBe('5_concept');
    expect(conceptDirName(5, '///')).toBe('5_concept');
  });

  it('caps a runaway repeat count', () => {
    expect(conceptDirName(999999, 'x')).toBe('9999_x');
  });
});

describe('assignExportNames', () => {
  it('keeps the original basename', () => {
    expect(assignExportNames(['a/b/photo.jpg'])).toEqual(['photo.jpg']);
  });

  it('resolves the merged-phone-export collision instead of overwriting', () => {
    const out = assignExportNames(['jan/IMG_0001.JPG', 'feb/IMG_0001.JPG', 'mar/IMG_0001.JPG']);
    expect(new Set(out).size).toBe(3);
    expect(out[0]).toBe('IMG_0001.JPG');
    expect(out[1]).toBe('IMG_0001_2.JPG');
  });

  it('treats a case-only difference as a collision — macOS and Windows are case-insensitive', () => {
    const out = assignExportNames(['a/x.jpg', 'b/X.JPG']);
    expect(new Set(out.map((s) => s.toLowerCase())).size).toBe(2);
  });

  it('sanitises while assigning', () => {
    expect(assignExportNames(['../../evil.jpg'])[0]).toBe('evil.jpg');
  });
});

describe('captions', () => {
  it('never produces an empty caption — an empty .txt aborts a kohya run outright', () => {
    expect(captionText({ repeats: 1, concept: 'sks dog', caption: '' })).toBe('sks dog');
    expect(captionText({ repeats: 1, concept: '', caption: '   ' })).toBe('concept');
  });

  it('collapses to one line, because sd-scripts uses lines[0] and discards the rest', () => {
    expect(captionText({ repeats: 1, concept: 'x', caption: 'a photo\nof a dog' })).toBe('a photo of a dog');
  });

  it('emits UTF-8 with NO byte-order mark', () => {
    const b = captionBytes('sks dog');
    expect(b[0]).not.toBe(0xef);
    expect(new TextDecoder().decode(b)).toBe('sks dog\n');
  });

  it('round-trips non-ASCII', () => {
    expect(new TextDecoder().decode(captionBytes('café münchen'))).toBe('café münchen\n');
  });
});

describe('metadataLine', () => {
  it('carries file_name, and BOTH text and prompt', () => {
    const o = JSON.parse(metadataLine(rec(0, 'a/b.jpg'), 'b.jpg', 'a photo of sks', 3));
    expect(o.file_name).toBe('b.jpg');
    expect(o.text).toBe('a photo of sks');
    expect(o.prompt).toBe('a photo of sks');
  });

  it('is one JSON object per line with a trailing newline', () => {
    const line = metadataLine(rec(0, 'a.jpg'), 'a.jpg', 'x', 1);
    expect(line.endsWith('\n')).toBe(true);
    expect(line.trimEnd()).not.toContain('\n');
  });

  it('keeps the source path so a row traces back to the original file', () => {
    expect(JSON.parse(metadataLine(rec(0, 'trip/day2/x.jpg'), 'x.jpg', 'c', 1)).source_path).toBe('trip/day2/x.jpg');
  });

  it('escapes a filename containing a quote', () => {
    const line = metadataLine(rec(0, 'a"b.jpg'), 'a"b.jpg', 'c', 1);
    expect(() => JSON.parse(line)).not.toThrow();
    expect(JSON.parse(line).file_name).toBe('a"b.jpg');
  });
});

describe('datasetToml', () => {
  it('states num_repeats and class_tokens, which the folder name cannot supply on the TOML path', () => {
    const plan = planExport([rec(0, 'a.jpg')], { repeats: 12, concept: 'sks', caption: 'a photo of sks' });
    const toml = datasetToml(plan);
    expect(toml).toContain('num_repeats = 12');
    expect(toml).toContain('class_tokens = "a photo of sks"');
    expect(toml).toContain('image_dir = "images/12_sks"');
  });

  it('escapes a quote in the caption rather than producing invalid TOML', () => {
    const plan = planExport([rec(0, 'a.jpg')], { repeats: 1, concept: 'x', caption: 'a "thing"' });
    expect(datasetToml(plan)).toContain('class_tokens = "a \\"thing\\""');
  });
});

describe('planExport', () => {
  it('flags a kept image whose extension kohya will not glob', () => {
    const plan = planExport([rec(0, 'a.jpg'), rec(1, 'b.avif'), rec(2, 'c.heic')], {
      repeats: 1,
      concept: 'x',
      caption: 'x',
    });
    expect(plan.unsupported).toEqual([1, 2]);
  });

  it('accepts every extension sd-scripts globs by default', () => {
    const paths = ['a.png', 'b.jpg', 'c.jpeg', 'd.webp', 'e.bmp'];
    const plan = planExport(paths.map((p, i) => rec(i, p)), { repeats: 1, concept: 'x', caption: 'x' });
    expect(plan.unsupported).toEqual([]);
  });
});

describe('reportCsv', () => {
  it('THE INVARIANT: one row per input image, plus a header', () => {
    const records = Array.from({ length: 7 }, (_, i) => rec(i, `p${i}.jpg`));
    const out = buildGroups(records, [{ a: 0, b: 1, via: 'hash', score: 2 }], {
      ...DEFAULT_THRESHOLDS,
      blurRatio: 0,
    });
    const plan = planExport(
      records.filter((r) => out.kept.includes(r.id)),
      { repeats: 1, concept: 'x', caption: 'x' },
    );
    const rows = [...reportCsv({ records, decisions: out.decisions, groups: out.groups, plan })];
    expect(rows).toHaveLength(records.length + 1);
    expect(rows[0]).toBe(REPORT_HEADER.join(',') + '\r\n');
  });

  it('every row has the same field count as the header', () => {
    const records = [rec(0, 'a.jpg'), rec(1, 'b.jpg')];
    const out = buildGroups(records, [], { ...DEFAULT_THRESHOLDS, blurRatio: 0 });
    const plan = planExport(records, { repeats: 1, concept: 'x', caption: 'x' });
    for (const row of [...reportCsv({ records, decisions: out.decisions, groups: out.groups, plan })]) {
      // No field here can contain a comma except inside quotes, and none of these do.
      expect(row.trimEnd().split(',')).toHaveLength(REPORT_HEADER.length);
    }
  });
});

describe('csvField', () => {
  it('quotes a field containing a comma', () => {
    expect(csvField('a,b')).toBe('"a,b"');
  });

  it('quotes on a semicolon too, for German and French Excel', () => {
    expect(csvField('a;b')).toBe('"a;b"');
  });

  it('doubles an embedded quote', () => {
    expect(csvField('say "hi"')).toBe('"say ""hi"""');
  });

  it('defuses formula injection from an attacker-supplied filename', () => {
    expect(csvField('=cmd|calc')).toBe("'=cmd|calc");
    expect(csvField('@SUM(1)')).toBe("'@SUM(1)");
    expect(csvField('-2+3')).toBe("'-2+3");
  });

  it('turns a newline in a filename into a visible escape, keeping one row on one line', () => {
    expect(csvField('a\nb')).toBe('a\\nb');
    expect(csvField('a\nb')).not.toContain('\n');
  });

  it('quotes leading and trailing whitespace so it survives a round trip', () => {
    expect(csvField(' a ')).toBe('" a "');
  });

  it('leaves an ordinary value untouched', () => {
    expect(csvField('IMG_0001.JPG')).toBe('IMG_0001.JPG');
  });
});

describe('embeddingManifest', () => {
  it('describes a shape that matches the row list', () => {
    const m = JSON.parse(embeddingManifest([0, 1, 2], ['a', 'b', 'c'], 512, 'mobileclip_s0'));
    expect(m.shape).toEqual([3, 512]);
    expect(m.rows).toEqual(['a', 'b', 'c']);
    expect(m.normalised).toContain('L2');
  });
});
