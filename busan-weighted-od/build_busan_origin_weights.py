"""Create census-block origin weights and a reproducible sample for the Busan road graph.

Usage: python build_busan_origin_weights.py SGIS_ADM_CODE.xls [--samples N] [--seed N]
Dependencies: xlrd, numpy, shapely, pyproj, pyogrio.
"""

import argparse
from collections import Counter, defaultdict
import csv
from io import TextIOWrapper
import json
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

import numpy as np
from pyogrio.raw import read, write
from pyproj import Transformer
import shapely

from busan_resident_origins import sample_origins


POPULATION_FILE = Path("busan_residents_202611.json")
BOUNDARY_FILE = Path("data/bnd_oa_21_2025_2Q.zip")
STATISTICS_FILE = Path("data/_census_reqdoc_1796972258008.zip")
ROAD_FILE = Path("busan_osm_20261210.gpkg")
OUTPUT = Path("busan_origin_weights_202611.gpkg")
PROJECT = Transformer.from_crs(4326, 5179, always_xy=True).transform


def dong_key(district, dong):
    dong = re.sub(r"[\s·ㆍ.]|제(?=\d)", "", unicodedata.normalize("NFKC", dong))
    if district == "연제구":
        # SGIS uses 거1동 ... 거4동 for MOIS 거제제1동 ... 거제제4동.
        dong = re.sub(r"^거제?(?=[1-4]동$)", "거제", dong)
    return district, dong


def read_crosswalk(path, residents):
    import xlrd

    workbook = xlrd.open_workbook(path, on_demand=True)
    sheet = workbook.sheet_by_name("2025년 6월")
    lookup = {dong_key(row["district"], row["dong"]): row for row in residents}
    if len(lookup) != len(residents):
        raise ValueError("Ambiguous MOIS administrative dong names")
    crosswalk = {}
    for index in range(2, sheet.nrows):
        sido, city, district_code, district, dong_code, dong = sheet.row_values(index)
        if city != "부산광역시":
            continue
        sgis_code = f"{int(sido):02d}{int(district_code):03d}{int(dong_code):03d}"
        if sgis_code in crosswalk:
            raise ValueError(f"Duplicate SGIS dong code {sgis_code}")
        crosswalk[sgis_code] = lookup[dong_key(district, dong)] | {"sgis_dong_name": dong}
    if Counter(row["dong_code"] for row in crosswalk.values()) != Counter(row["dong_code"] for row in residents):
        raise ValueError("SGIS and MOIS codes are not a one-to-one crosswalk")
    return crosswalk


def read_census_population():
    with ZipFile(STATISTICS_FILE) as archive:
        names = {item.filename if item.flag_bits & 2048 else item.filename.encode("cp437").decode("cp949"): item
                 for item in archive.infolist()}
        with TextIOWrapper(archive.open(names["21_2024년_인구총괄(총인구).csv"]), encoding="cp949") as stream:
            populations = {}
            for year, code, indicator, population in csv.reader(stream):
                if year == "2024" and indicator == "to_in_001":
                    if code in populations or not population.isdecimal():
                        raise ValueError(f"Invalid SGIS population for block {code}")
                    populations[code] = int(population)
    return populations


def polygon_parts(geometry):
    if geometry.geom_type == "Polygon":
        yield geometry
    elif geometry.geom_type in {"MultiPolygon", "GeometryCollection"}:
        for part in geometry.geoms:
            yield from polygon_parts(part)


def build_weights(crosswalk, city_population):
    counts = read_census_population()
    meta, _, geoms, values = read(f"zip://{BOUNDARY_FILE.resolve().as_posix()}")
    if meta["crs"] != "EPSG:5179":
        raise ValueError("Unexpected census boundary coordinate system")
    dates, admin_codes, block_ids = values
    if set(dates) != {"20250630"} or set(block_ids) != counts.keys() or len(block_ids) != len(counts):
        raise ValueError("Census block boundaries and population rows do not match exactly")
    if set(admin_codes) != crosswalk.keys():
        raise ValueError("Boundary dong codes and the official crosswalk do not match exactly")

    totals = defaultdict(int)
    for admin_code, block_id in zip(admin_codes, block_ids):
        totals[admin_code] += counts[block_id]
    if min(totals.values()) <= 0:
        raise ValueError("Cannot calculate within-dong weights for dong without census population")

    records = []
    repairs = []
    check = defaultdict(float)
    for admin_code, block_id, geom in zip(admin_codes, block_ids, shapely.from_wkb(geoms)):
        if not geom.is_valid:
            repaired = shapely.union_all(list(polygon_parts(shapely.make_valid(geom))))
            repairs.append(dict(block_id=block_id, area_delta_m2=repaired.area - geom.area))
            geom = repaired
        if not geom.is_valid or geom.area <= 0:
            raise ValueError(f"Unusable census block geometry: {block_id}")
        if geom.geom_type == "Polygon":
            geom = shapely.MultiPolygon([geom])
        resident = crosswalk[admin_code]
        ratio = counts[block_id] / totals[admin_code]
        adjusted = resident["registered_population"] * ratio
        check[resident["dong_code"]] += adjusted
        records.append(dict(block_id=block_id, sgis_dong_code=admin_code,
                            dong_code=resident["dong_code"], district=resident["district"], dong=resident["dong"],
                            sgis_dong_name=resident["sgis_dong_name"], census_population=counts[block_id],
                            census_dong_population=totals[admin_code], dong_population_202611=resident["registered_population"],
                            weight_within_dong=ratio, adjusted_population_202611=adjusted,
                            weight_citywide=adjusted / city_population, geometry=geom))
    error = max(abs(check[row["dong_code"]] - row["registered_population"]) for row in crosswalk.values())
    if error > 1e-7 or abs(sum(check.values()) - city_population) > 1e-6:
        raise ValueError("Adjusted population does not preserve MOIS dong totals")
    return records, repairs, error


def sample_and_snap(dongs, blocks, count, seed):
    samples = sample_origins(dongs, blocks, count, seed)
    points = shapely.points([(row["x"], row["y"]) for row in samples])
    polygons = {row["block_id"]: row["geometry"] for row in blocks}
    if not shapely.contains([polygons[row["block_id"]] for row in samples], points).all():
        raise ValueError("Found a random sample outside its assigned block")
    return snap_points(samples, points, seed, "origin_id")


def snap_points(samples, points, seed, id_field):
    count = len(points)
    fields = ["edge_id", "u", "v", "key", "weak_component"]
    meta, _, wkb, values = read(ROAD_FILE, layer="road_edges", columns=fields)
    road = dict(zip(meta["fields"], values))
    order = np.argsort(road["edge_id"])
    lines = shapely.transform(shapely.from_wkb(wkb)[order], PROJECT, interleaved=False)
    pairs = shapely.STRtree(lines).query_nearest(points, all_matches=True)
    chosen = np.full(count, len(lines), dtype=np.int64)
    # Retain tied directions and a deterministic representative for display.
    np.minimum.at(chosen, pairs[0], pairs[1])
    tied_edge_ids = defaultdict(list)
    for origin, edge_index in zip(*pairs):
        tied_edge_ids[origin].append(int(road["edge_id"][order[edge_index]]))
    on_road = lines[chosen]
    fraction = shapely.line_locate_point(on_road, points, normalized=True)
    snapped = shapely.line_interpolate_point(on_road, fraction, normalized=True)
    distance = shapely.distance(points, snapped)
    if not np.isfinite(distance).all() or not np.logical_and(fraction >= 0, fraction <= 1).all():
        raise ValueError("Invalid projected road positions")
    raw_rows, snapped_rows = [], []
    for i, (sample, point, road_point, position, snap_distance) in enumerate(zip(samples, points, snapped, fraction, distance)):
        record = dict({id_field: i + 1}, **sample, seed=seed)
        raw_rows.append(record | {"geometry": point})
        edge = {field: int(road[field][order[chosen[i]]]) for field in fields}
        snapped_rows.append(record | edge | dict(edge_fraction=float(position), snap_distance_m=float(snap_distance),
            nearest_edge_ids=json.dumps(sorted(tied_edge_ids[i])), geometry=road_point))
    return raw_rows, snapped_rows, distance


def write_layer(path, name, records, geometry_type, append=False):
    fields = [field for field in records[0] if field != "geometry"]
    write(path, shapely.to_wkb([row["geometry"] for row in records]),
          [np.asarray([row[field] for row in records]) for field in fields], fields,
          layer=name, driver="GPKG", geometry_type=geometry_type, crs="EPSG:5179", append=append)


def main(codes, count, seed):
    residential = json.loads(POPULATION_FILE.read_text(encoding="utf-8"))
    dongs = residential["dongs"]
    city_population = residential["registered_population"]
    blocks, repairs, error = build_weights(read_crosswalk(codes, dongs), city_population)
    raw, snapped, distances = sample_and_snap(dongs, blocks, count, seed)
    temporary = OUTPUT.with_name(OUTPUT.stem + ".building.gpkg")
    temporary.unlink(missing_ok=True)
    write_layer(temporary, "census_block_origin_weights", blocks, "MultiPolygon")
    write_layer(temporary, "random_origins", raw, "Point", append=True)
    write_layer(temporary, "origins_snapped_to_roads", snapped, "Point", append=True)
    temporary.replace(OUTPUT)

    qa = dict(population_month=residential["reference_month"], population_source=residential["source"],
              census_statistics_year=2024, census_boundary_date="2025-06-30",
              sgis_code_source="https://sgis.mods.go.kr/upload/census/adm_code.xls",
              sgis_source_archives=[STATISTICS_FILE.as_posix(), BOUNDARY_FILE.as_posix()],
              census_blocks=len(blocks), inhabited_blocks=sum(row["census_population"] > 0 for row in blocks),
              administrative_dongs=len(dongs), census_population=sum(row["census_population"] for row in blocks),
              adjusted_population=city_population, max_dong_reconciliation_error=error,
              repaired_geometries=repairs, random_sample_count=count, random_seed=seed,
              distinct_random_points=len({(row["x"], row["y"]) for row in raw}),
              random_points_inside_assigned_block=count, snap_distance_median_m=float(np.median(distances)),
              snap_distance_p95_m=float(np.percentile(distances, 95)), snap_distance_max_m=float(distances.max()),
              snap_distance_above_500m=int((distances > 500).sum()),
              snap_edges_outside_main_weak_component=sum(row["weak_component"] != 1 for row in snapped))
    OUTPUT.with_suffix(".qa.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(qa, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("codes", type=Path)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args()
    if args.samples <= 0 or args.seed < 0:
        parser.error("A positive sample count and nonnegative seed are required")
    main(args.codes, args.samples, args.seed)
