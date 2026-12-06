"""Independent standard-library ZIP/GPIF check; not a Guitar Pro application test."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET


def inspect(path: Path, expect_reference: bool = False) -> dict:
    with ZipFile(path) as archive:
        assert archive.testzip() is None, "ZIP checksum failure"
        names = archive.namelist()
        assert len(names) == len(set(names)), "Duplicate ZIP entries"
        assert "Content/score.gpif" in names, "Missing GPIF"
        assert sum(entry.file_size for entry in archive.infolist()) < 10_000_000
        container_version = archive.read("VERSION").decode("utf8")
        root = ET.fromstring(archive.read("Content/score.gpif"))
    assert root.tag == "GPIF", f"Unexpected root {root.tag}"
    for container in ["Tracks", "MasterBars", "Bars", "Voices", "Beats", "Notes", "Rhythms"]:
        assert root.find(container) is not None, f"Missing {container}"
    for container in ["Tracks", "Bars", "Voices", "Beats", "Notes", "Rhythms"]:
        ids = [element.attrib["id"] for element in root.find(container)]
        assert len(ids) == len(set(ids)), f"Duplicate IDs in {container}"
    for container, references, target in [
        ("MasterBars", "Bars", "Bars"),
        ("Bars", "Voices", "Voices"),
        ("Voices", "Beats", "Beats"),
        ("Beats", "Notes", "Notes"),
    ]:
        target_ids = {element.attrib["id"] for element in root.find(target)}
        for element in root.find(container):
            for reference in element.findtext(references, "").split():
                assert reference == "-1" or reference in target_ids, f"Dangling {target} reference {reference}"
    if expect_reference:
        assert len(root.find("Tracks")) == 2
        assert len(root.find("MasterBars")) == 7
        assert len(root.find("Notes")) == 33
        tracks = root.find("Tracks")
        assert tracks[0].findtext("Staves/Staff/Properties/Property[@name='CapoFret']/Fret") == "2"
        assert tracks[1].findtext("Staves/Staff/Properties/Property[@name='Tuning']/Pitches") == "38 45 50 55 59 64"
        notes = root.find("Notes")
        assert [note.findtext("Properties/Property[@name='Midi']/Number") for note in notes[:4]] == ["66", "78", "75", "75"]
        assert [note.findtext("Properties/Property[@name='Fret']/Fret") for note in notes[:4]] == ["0", "12", "14", "14"]
        assert notes[2].findtext("Properties/Property[@name='BendDestinationValue']/Float") == "50"
        assert notes[3].findtext("Properties/Property[@name='BendDestinationValue']/Float") == "100"
        assert root.find("MasterBars")[-1].findtext("Time") == "3/4"
    result = {
        "file": str(path),
        "entries": names,
        "container_version": container_version,
        "gpif_version": root.findtext("GPVersion"),
        "gpif_revision_required": root.find("GPRevision").attrib.get("required"),
        "encoding": root.findtext("Encoding/EncodingDescription"),
        "tracks": len(root.find("Tracks")),
        "master_bars": len(root.find("MasterBars")),
        "notes": len(root.find("Notes")),
        "reference_expectations": "passed" if expect_reference else "not requested",
        "scope": "ZIP CRC + XML structure/references; application compatibility remains unverified",
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--expect-reference", action="store_true")
    parser.add_argument("--output", type=Path, help="Also write the JSON result as UTF-8")
    args = parser.parse_args()
    result = inspect(args.file, args.expect_reference)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
