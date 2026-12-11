"""Prepare MOIS population totals and draw area-uniform origins in census blocks.

Usage: python busan_resident_origins.py MOIS_CSV OUTPUT_JSON

To use sample_origins, supply joined census-block features in EPSG:5179 with
block_id, dong_code (2026 MOIS), census_population, and a Shapely geometry.
When a historical block spans current dongs, split it first and supply each
piece with its apportioned census population and a unique block_id.
"""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re


MOIS_SOURCE = "https://jumin.mois.go.kr/statMonth.do"


def read_mois_totals(source):
    dongs = []
    districts = {}
    busan_total = None
    with source.open(encoding="cp949", newline="") as stream:
        rows = csv.DictReader(stream)
        total_column = next(column for column in rows.fieldnames if column.endswith("_총인구수"))
        month = re.fullmatch(r"(\d{4})년(\d{1,2})월_총인구수", total_column)
        reference_month = f"{int(month[1]):04d}-{int(month[2]):02d}"
        for row in rows:
            match = re.fullmatch(r"(.+?)\s*\((26\d{8})\)", row["행정구역"].strip())
            if not match:
                continue
            label, code = match.groups()
            population = int(row[total_column].replace(",", ""))
            if code == "2600000000":
                busan_total = population
            elif code.endswith("00000"):
                districts[code[:5]] = population
            else:
                _, district, dong = label.split(maxsplit=2)
                dongs.append(dict(dong_code=code, district=district, dong=dong,
                                  registered_population=population))

    by_district = defaultdict(int)
    for dong in dongs:
        by_district[dong["dong_code"][:5]] += dong["registered_population"]
    if (len(districts) != 16 or dict(by_district) != districts or sum(districts.values()) != busan_total
            or len({dong["dong_code"] for dong in dongs}) != len(dongs)):
        raise ValueError("Busan administrative dong populations do not reconcile with city and district totals")

    for dong in dongs:
        dong["probability_citywide"] = dong["registered_population"] / busan_total
    return dict(reference_month=reference_month, city="부산광역시", source=MOIS_SOURCE,
                source_scope="주민등록인구 전체 (외국인 제외)", registered_population=busan_total,
                district_count=len(districts), dong_count=len(dongs), dongs=dongs)


def uniform_polygon_points(polygon, count, rng):
    """Draw independent area-uniform points from a polygon in a projected CRS."""
    import numpy as np
    import shapely

    shapely.prepare(polygon)
    low_x, low_y, high_x, high_y = polygon.bounds
    points = np.empty((count, 2))
    filled = 0
    while filled < count:
        batch = max(32, min((count - filled) * 2, 4096))
        xy = rng.uniform((low_x, low_y), (high_x, high_y), size=(batch, 2))
        accepted = xy[shapely.contains_xy(polygon, xy[:, 0], xy[:, 1])][:count - filled]
        points[filled:filled + len(accepted)] = accepted
        filled += len(accepted)
    return points


def sample_origins(dongs, blocks, count, seed):
    """Return independent random points with their dong and census-block IDs."""
    import numpy as np

    groups = defaultdict(list)
    known_dongs = {dong["dong_code"] for dong in dongs}
    for block in blocks:
        weight = block["census_population"]
        geom = block["geometry"]
        if block["dong_code"] not in known_dongs or not math.isfinite(weight) or weight < 0:
            raise ValueError(f"Invalid census population or 2026 dong code for {block['block_id']}")
        if weight == 0:
            continue
        if geom.geom_type not in {"Polygon", "MultiPolygon"} or not geom.is_valid or geom.area <= 0:
            raise ValueError(f"Invalid census-block polygon for {block['block_id']}")
        groups[block["dong_code"]].append(block)

    occupied_dongs = [dong for dong in dongs if dong["registered_population"] > 0]
    missing = [dong["dong_code"] for dong in occupied_dongs if not groups[dong["dong_code"]]]
    if missing:
        raise ValueError(f"Missing positive census-block weights for {', '.join(missing)}")

    rng = np.random.default_rng(seed)
    totals = np.asarray([dong["registered_population"] for dong in occupied_dongs], dtype=float)
    draws = rng.choice(len(totals), size=count, p=totals / totals.sum())
    points = [None] * count
    for i in np.unique(draws):
        dong_code = occupied_dongs[i]["dong_code"]
        candidates = groups[dong_code]
        weights = np.asarray([block["census_population"] for block in candidates], dtype=float)
        slots = np.flatnonzero(draws == i)
        selected_blocks = rng.choice(len(weights), size=len(slots), p=weights / weights.sum())
        for j in np.unique(selected_blocks):
            block = candidates[j]
            target = slots[selected_blocks == j]
            for slot, (x, y) in zip(target, uniform_polygon_points(block["geometry"], len(target), rng)):
                points[slot] = dict(dong_code=dong_code, block_id=block["block_id"], x=float(x), y=float(y))
    return points


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    population = read_mois_totals(args.source)
    args.output.write_text(json.dumps(population, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(population["reference_month"], population["district_count"], population["dong_count"],
          population["registered_population"])
