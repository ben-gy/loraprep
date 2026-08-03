# Additional terms

These terms are the "additional terms" referred to in section 7 of the GNU Affero
General Public License version 3, which governs this work (see [LICENSE](./LICENSE)).

## Attribution requirement — AGPL-3.0 section 7(b)

As permitted by section 7(b) of the AGPL, you must preserve reasonable legal
notices and author attributions in the work and in the material it displays.

Concretely, if you convey this work — or run a modified version of it where other
people can interact with it over a network — you must keep visible in the user
interface an attribution reading substantially:

> Built by benrichardson.dev

with a working link to <https://benrichardson.dev/>, and you must retain the
copyright notices in the source files.

You may add your own attribution alongside it. You may not remove or obscure this
one.

## What the licence does not cover

Loraprep reads images you supply and writes files back out. **The outputs are
yours.** Nothing about the AGPL reaches `dataset.zip`, `dedup-report.csv`,
`metadata.jsonl`, `embeddings.f32` or any other artefact Loraprep produces from
your images — they are derived from your input, not from Loraprep's source, and you
may do anything you like with them, including train a commercial model on them.

Loraprep downloads a third-party model at runtime (the vision tower of an
open-weights CLIP-family model, fetched from Hugging Face). That model is not part
of this codebase and keeps its own licence, which is named in the interface. The
AGPL here covers Loraprep's own code only.

## Commercial licence

A separate commercial licence, without the copyleft and attribution obligations
above, is available on request: <hi@ben.gy>.

## Warranty

There is none. See sections 15 and 16 of the AGPL. This is a similarity tool built
on perceptual hashing and image embeddings: it will group images that are not
duplicates, and it will miss duplicates that it should have caught. Nothing it
removes is deleted from your disk — it only chooses what to put in an export — but
you should look at what it grouped before you train on the result.
