# Contributing

Thanks for wanting to help.

## Copyright assignment is required

Loraprep is dual-licensed: AGPL-3.0-or-later for everyone, plus a commercial
licence for people who cannot accept copyleft. That arrangement only stays possible
while a single party holds the copyright in the whole codebase. The moment someone
else's copyright is in the tree without an assignment, the commercial licence can no
longer be offered.

So, by opening a pull request you agree that:

1. You assign the copyright in your contribution to Ben Richardson, and to the
   extent assignment is not possible in your jurisdiction, you grant a perpetual,
   worldwide, irrevocable, royalty-free licence to use, modify, sublicense and
   relicense it — including under proprietary terms.
2. The work is yours to give: you wrote it, and no employer or client has a claim
   on it.
3. You are happy for it to ship under both the AGPL and the commercial licence.

If you cannot agree to that, please open an issue describing the change instead of
a pull request. A clear bug report is genuinely valuable and carries no such
strings.

## Practicalities

```bash
npm install
npm test          # the unit suite
npm run dev       # vite dev server
npm run build     # tsc + vite build
```

Before opening a pull request:

- `npm test` and `npm run build` both pass.
- New logic has tests. The pure cores — the dHash, the Hamming distance, the
  sharpness measure, the union-find grouping, the keeper selection, the CSV and
  JSONL writers, the ZIP path builder — are all unit-tested, and anything you add
  to them should be too.

## The bar for a new similarity signal

**Loraprep must never silently drop an image.** Every image the user supplied
appears in the export set or in `dedup-report.csv` with a named reason and the file
it was judged against. A change that makes an image vanish from both is a bug, and
there is a test asserting the two sets partition the input.

A new grouping signal is only accepted if:

1. It is a **pure function** of pixel data or of an embedding, unit-tested against
   fixtures with known answers, and
2. It comes with the honest statement of what it does *not* catch, wired into the
   Limits modal — not into a code comment.

Thresholds must stay user-visible and draggable with a live preview of the affected
groups. A hidden constant that decides which of someone's photos get thrown away is
not acceptable in this tool, however well it is tuned.

## What is not in scope

Anything that introduces a runtime backend, a tracker, telemetry, or a network call
carrying user images. The only network request Loraprep makes at runtime is an
anonymous GET of a public model file, and it is named in the Privacy modal. Faces,
client photography and unreleased product shots are exactly what people put into
this tool; that guarantee is the project, not an implementation detail.

- New first-party source files carry the three-line SPDX header used everywhere
  else. Never edit files under `src/vendor/` or any `*.min.js`.
