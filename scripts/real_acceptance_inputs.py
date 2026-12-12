"""Describe private acceptance inputs without committing music or changing originals.

Output belongs in ignored artifacts/. References with different written note counts
are deliberately checked only at the explicitly listed correspondence positions.
"""

import argparse
import hashlib
import json
from pathlib import Path

from scripts.check_real_audio import PAIRS
from tab_refiner.gp import ROOT, import_gp


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def describe():
    cases = []
    for name, filename in PAIRS:
        draft = ROOT / "real-test/tab-test" / filename
        video = ROOT / "real-test/video-test" / f"{name}.mp4"
        reference_name = "bass-finger-and-pick-melody" if name.startswith("bass") else name
        reference = ROOT / "real-test/tab-test/try-version" / f"{reference_name}.gp"
        source = import_gp(draft.read_bytes())
        truth = import_gp(reference.read_bytes())
        if name.startswith("first"):
            positions = [(1, 3)]  # User: two attacks; repeated GP notes are sustain.
            scope = "Two attacks confirmed by user; repeated reference notes are sustain."
        elif name.startswith("second"):
            positions = [(1, 1), (len(source["events"]) - 1, len(truth["events"]) - 1)]
            scope = "Second and final draft events only; no asserted 11-to-15 full alignment."
        elif name.startswith("third"):
            positions = [(0, 0), (6, 6)]
            scope = "Leading phrase positions only; no asserted 17-to-44 full alignment."
        else:
            positions = [(0, 0), (1, 1)]
            scope = "Same 23-event written structure; both changed events checked."
        targets = []
        for index, ref_index in positions:
            old, new = source["events"][index], truth["events"][ref_index]
            assert (old["string"], old["fret"]) != (new["string"], new["fret"])
            targets.append({"index": index, **{k: new[k] for k in ("string", "fret", "base_midi")}})
        cases.append(
            {
                "name": name,
                "draft": str(draft),
                "video": str(video),
                "reference": str(reference),
                "hashes": {"draft": digest(draft), "video": digest(video), "reference": digest(reference)},
                "draft_notes": len(source["events"]),
                "reference_notes": len(truth["events"]),
                "draft_diagnostics": len(source["diagnostics"]),
                "reference_diagnostics": len(truth["diagnostics"]),
                "bpm": source["tempo"][0]["bpm"],
                "targets": targets,
                "scope": scope,
                "expected_written": (
                    [[e[k] for k in ("track", "string", "fret", "base_midi")] for e in truth["events"]]
                    if name.startswith("bass")
                    else None
                ),
            }
        )
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(describe(), ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
