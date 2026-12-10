"""Read raw MFWD annotations without changing labels or assigning periods."""
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
import csv
import math
import re


# Documented in the original MFWD prepare_data.py merge_varieties().
# Normalize names for matching only; preserve each raw label_id in outputs.
VARIETY_TO_SPECIES = {
    "ZEAKJ": "ZEAMX", "ZEALP": "ZEAMX",
    "SORFR": "SORVU", "SORHA": "SORVU", "SORKM": "SORVU",
    "SORKS": "SORVU", "SORRS": "SORVU", "SORSA": "SORVU",
}
NAME_PATTERN = re.compile(
    r"^(?P<label>[^_]+)_(?P<tray>\d+)_"
    r"(?P<time>\d{4}Y\d{2}M\d{2}D_\d{2}H\d{2}M\d{2}S)_img$"
)


def parse_name(filename):
    name = PurePosixPath(str(filename).replace("\\", "/")).name
    if name.endswith((".jpeg", ".png", ".jpg")):
        name = name.rsplit(".", 1)[0]
    match = NAME_PATTERN.fullmatch(name)
    if match is None:
        raise ValueError(f"Unexpected MFWD filename: {filename}")
    captured = datetime.strptime(match["time"], "%YY%mM%dD_%HH%MM%SS")
    return match["label"], match["tray"], captured


@dataclass(frozen=True)
class Annotation:
    filename: str
    tray_id: str
    track_id: str
    label_id: str
    bbox_id: str
    bbox: tuple
    captured: datetime


class AnnotationIndex:
    def __init__(self, csv_path):
        self.by_filename = defaultdict(list)
        self.by_observation = defaultdict(set)
        self.tracks = defaultdict(list)
        self.tray_times = defaultdict(set)
        self.errors = []
        self.row_count = 0
        with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"filename", "tray_id", "track_id", "label_id", "bbox_id",
                        "xmin", "ymin", "xmax", "ymax"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"CSV missing columns: {required - set(reader.fieldnames or [])}")
            for number, row in enumerate(reader, start=2):
                self.row_count += 1
                try:
                    filename = row["filename"].strip().replace("\\", "/")
                    _, tray, captured = parse_name(filename)
                    if tray != row["tray_id"].strip():
                        raise ValueError("filename and tray_id disagree")
                    coords = tuple(float(row[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
                    if not all(math.isfinite(x) and x.is_integer() for x in coords):
                        raise ValueError("bbox must have finite integer coordinates")
                    annotation = Annotation(filename, tray, row["track_id"].strip(),
                                            row["label_id"].strip(), row["bbox_id"].strip(),
                                            tuple(int(x) for x in coords), captured)
                    if not annotation.track_id or not annotation.bbox_id:
                        raise ValueError("empty track_id/bbox_id")
                except (ValueError, TypeError) as error:
                    self.errors.append({"row": number, "filename": row.get("filename", ""),
                                        "error": str(error)})
                    continue
                self.by_filename[filename].append(annotation)
                self.by_observation[(tray, captured)].add(filename)
                self.tracks[(tray, annotation.track_id)].append(annotation)
                self.tray_times[tray].add(captured)

    def match_image(self, image_path, image_root):
        relative = Path(image_path).relative_to(image_root)
        if len(relative.parts) < 3:
            return [], "invalid_directory", ""
        folder, tray = relative.parts[:2]
        label, name_tray, captured = parse_name(relative.name)
        if name_tray != tray:
            return [], "tray_mismatch", ""
        expected = f"{folder}/{tray}/{Path(relative.name).stem}"
        if expected in self.by_filename:
            return self.by_filename[expected], "exact", expected
        candidates = self.by_observation.get((tray, captured), set())
        if len(candidates) != 1:
            return [], "missing" if not candidates else "ambiguous", ""
        candidate = next(iter(candidates))
        csv_label, _, _ = parse_name(candidate)
        same_directory = str(PurePosixPath(candidate).parent) == f"{folder}/{tray}"
        canonical = lambda value: VARIETY_TO_SPECIES.get(value, value)
        if same_directory and canonical(csv_label) == canonical(label):
            return self.by_filename[candidate], "documented_variety_alias", candidate
        return self.by_filename[candidate], "unverified_time_candidate", candidate


def elapsed_days(current, reference):
    return (current - reference).total_seconds() / 86400
