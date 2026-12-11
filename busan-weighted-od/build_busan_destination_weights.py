"""Create destination weights and example samples from SGIS 100 m employment grids."""

import argparse
import csv
from io import TextIOWrapper
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from pyogrio.raw import read
import shapely

from build_busan_origin_weights import PROJECT, ROAD_FILE, STATISTICS_FILE, polygon_parts, snap_points, write_layer
from busan_resident_origins import uniform_polygon_points


GRID_REGIONS = ("마라", "마마")
OUTPUT = Path("busan_destination_weights_2024.gpkg")


def employment_counts():
    counts = {}
    with ZipFile(STATISTICS_FILE) as archive:
        positions = {entry.filename if entry.flag_bits & 2048 else entry.filename.encode("cp437").decode("cp949"): entry
                     for entry in archive.infolist()}
        for region in GRID_REGIONS:
            with TextIOWrapper(archive.open(positions[f"2024년_종사자_{region}_100M.csv"]), encoding="cp949") as stream:
                for year, code, indicator, workers in csv.reader(stream):
                    if year != "2024" or indicator != "to_em_020" or not workers.isdecimal() or code in counts:
                        raise ValueError(f"Unexpected SGIS employment value for {code}")
                    counts[code] = int(workers)
    return counts


def busan_boundary():
    meta, _, geometry, _ = read(ROAD_FILE, layer="busan_boundary", columns=[])
    if meta["crs"] != "EPSG:4326" or len(geometry) != 1:
        raise ValueError("Unexpected OSM city boundary")
    boundary = shapely.transform(shapely.from_wkb(geometry[0]), PROJECT, interleaved=False)
    shapely.prepare(boundary)
    return boundary


def build_grid(counts, boundary):
    records = []
    masks = set()
    for region in GRID_REGIONS:
        archive = Path(f"data/_grid_border_grid_2025_grid_{region}_grid_{region}.zip")
        meta, _, wkb, values = read(f"zip://{archive.resolve().as_posix()}", layer=f"grid_{region}_100M", bbox=boundary.bounds)
        if meta["crs"] != "EPSG:5179" or list(meta["fields"]) != ["GRID_CD"]:
            raise ValueError(f"Unexpected grid schema for {region}")
        codes = values[0]
        if masks.intersection(codes) or len(codes) != len(set(codes)):
            raise ValueError(f"Duplicate grid codes for {region}")
        masks.update(codes)
        workers = np.array([counts.get(code, 0) for code in codes])
        subset = workers > 0
        geoms = shapely.from_wkb(wkb[subset])
        intersects = shapely.intersects(boundary, geoms)
        for code, workers_2024, polygon in zip(codes[subset][intersects], workers[subset][intersects], geoms[intersects]):
            clipped = polygon
            if not shapely.covers(boundary, polygon):
                clipped = shapely.union_all(list(polygon_parts(shapely.intersection(polygon, boundary))))
            area = clipped.area
            if area <= 0:
                continue
            fraction = min(1.0, area / polygon.area)
            if not clipped.is_valid:
                raise ValueError(f"Invalid clipped employment geometry for {code}")
            records.append(dict(grid_id=str(code), workers_2024=int(workers_2024), area_share_in_busan=fraction,
                                workers_weight=float(workers_2024 * fraction),
                                geometry=shapely.MultiPolygon(list(polygon_parts(clipped)))))

    total = sum(row["workers_weight"] for row in records)
    for row in records:
        row["probability_citywide"] = row["workers_weight"] / total
    return records, total


def sample_destinations(records, count, seed):
    rng = np.random.default_rng(seed)
    probabilities = [cell["probability_citywide"] for cell in records]
    draws = rng.choice(len(records), count, p=probabilities)
    coordinates = np.empty((count, 2))
    for draw in np.unique(draws):
        selected = draws == draw
        coordinates[selected] = uniform_polygon_points(records[draw]["geometry"], selected.sum(), rng)
    points = shapely.points(coordinates)
    polygons = [records[draw]["geometry"] for draw in draws]
    if not shapely.contains(polygons, points).all():
        raise ValueError("Destination sample lies outside its selected grid geometry")
    attributes = [dict(grid_id=records[draw]["grid_id"], x=float(x), y=float(y))
                  for draw, (x, y) in zip(draws, coordinates)]
    return attributes, points


def main(count, seed):
    boundary = busan_boundary()
    grids, workers = build_grid(employment_counts(), boundary)
    samples, points = sample_destinations(grids, count, seed)
    if not shapely.covers(boundary, points).all():
        raise ValueError("Destination sample lies outside the Busan OSM boundary")
    raw, snapped, distances = snap_points(samples, points, seed, "destination_id")
    temp = OUTPUT.with_name(OUTPUT.stem + ".building.gpkg")
    temp.unlink(missing_ok=True)
    write_layer(temp, "employment_grid_weights", grids, "MultiPolygon")
    write_layer(temp, "random_destinations", raw, "Point", append=True)
    write_layer(temp, "destinations_snapped_to_roads", snapped, "Point", append=True)
    temp.replace(OUTPUT)

    qa = dict(employment_reference_year=2024, grid_resolution_m=100, grid_indicator="to_em_020",
              areas=list(GRID_REGIONS), source_archive=STATISTICS_FILE.as_posix(),
              newer_comparable_total_applied=False, weights_method="SGIS cell workers times cell area share inside Busan OSM boundary",
              positive_weight_cells=len(grids), cross_boundary_cells=sum(row["area_share_in_busan"] < 0.999999 for row in grids),
              positive_cells_source_workers=sum(row["workers_2024"] for row in grids), busan_workers_weight=workers,
              sum_citywide_probabilities=sum(row["probability_citywide"] for row in grids),
              random_sample_count=count, random_seed=seed, random_points_inside_assigned_grid=count,
              snap_distance_median_m=float(np.median(distances)), snap_distance_p95_m=float(np.percentile(distances, 95)),
              snap_distance_max_m=float(distances.max()), snap_distance_above_500m=int((distances > 500).sum()),
              snap_edges_outside_main_weak_component=sum(row["weak_component"] != 1 for row in snapped))
    OUTPUT.with_suffix(".qa.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(qa, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()
    if args.samples <= 0 or args.seed < 0:
        parser.error("A positive sample count and nonnegative seed are required")
    main(args.samples, args.seed)
