# Loraprep — Build Review

This file exists only to create a reviewable PR. All code is already deployed on `main`.

**Merge this PR to acknowledge the build.** Closing without merging is also fine.

## Links

- **Custom domain:** https://loraprep.benrichardson.dev — live, TLS certificate approved
- **GitHub Pages:** https://ben-gy.github.io/loraprep/ *(redirects to the custom domain)*

## Already done

| | |
|---|---|
| Cloudflare `CNAME loraprep → ben-gy.github.io` | created |
| GitHub Pages, workflow build type | enabled |
| TLS certificate | `approved` |
| Deploy workflow | passed |
| Live check | `200`, sample run verified in-browser on the production origin |

## What to look at first

1. **The similarity design.** The review screen has two sections and they have different powers:
   duplicates found by perceptual hash are set aside automatically, look-alikes found by the vision
   model are review-only and pre-select nothing. The measurements behind that split are in the
   Limits modal and in `src/core/similar.ts`.
2. **Try a sample → Analyse → Continue to the export.** The sample is 36 procedurally generated
   images with deliberate burst frames, blurred copies, resized copies and screenshots in it.
3. **The event log** (top right) names every network request as it happens.
