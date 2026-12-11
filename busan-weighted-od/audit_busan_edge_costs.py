"""Audit directional ITS-to-OSM attribute transfer and build positive edge costs.

Usage: python audit_busan_edge_costs.py DIRECTORY_WITH_MOCT_LINK_AND_NODE --source-zip NODELINK.ZIP
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
from pyogrio.raw import read, write
from pyproj import Transformer
import shapely


BASE = Path("busan_osm_20261210.gpkg")
OUTPUT = Path("busan_edge_costs_its_20261201.gpkg")
SOURCE_URL = "https://www.its.go.kr/opendata/nodelinkFileSDownload/DF_223/0"
SOURCE_DAY = "2026-12-01"
CRS = "EPSG:5179"
OSM_TO_METRIC = Transformer.from_crs(4326, CRS, always_xy=True).transform
LIMIT_DEFAULTS = {"motorway": 90, "motorway_link": 50, "trunk": 60, "trunk_link": 40,
                  "primary": 50, "primary_link": 40, "secondary": 50, "secondary_link": 30,
                  "tertiary": 40, "tertiary_link": 30, "unclassified": 30, "residential": 30,
                  "living_street": 20, "service": 20, "track": 20, "road": 30}
GRADE_FACTOR = {"motorway": 1.0, "trunk": 1.0, "primary": 1.03, "secondary": 1.06, "tertiary": 1.06}
LOCAL = {"unclassified", "residential", "living_street", "service", "track", "road"}
ATTRIBUTES = ("LANES", "MAX_SPD", "ROAD_RANK", "ROAD_TYPE", "CONNECT")
YEONGDO_FACILITY_SOURCE = "https://www.busan.go.kr/news/snsbusan01/view?dataNo=45737&gugun=Next"
YEONGDO_VIADUCT = {94075, 94076, 94077, 97806}
NAMHANG_SPAN = {10249, 22145}

# Reviewed carriageway corridors in this ITS release. Separation tolerances
# apply only after constraining the match to these checked directional links.
REVIEWED_CORRIDORS = [
    ([42022], ["1430002601"], 20),
    ([42021, 70905, 70903, 41997], ["1430002600", "1430003000", "1430003001", "1430003002", "1430003003"], 32),
    ([107285, 70906, 70904, 14147], [f"143000290{i}" for i in range(5)], 34),
    ([41996], ["1430002500"], 20),
    ([42019], ["1430002000"], 15),
    ([94075, 94076], [f"133010900{i}" for i in range(1, 5)], 23),
    ([94077, 97806], [f"133010910{i}" for i in range(1, 5)], 23),
    ([41557], ["1330098900"], 20), ([63653], ["1330098800"], 20),
    ([79821], ["1330099100", "1330099101"], 23),
    ([79822], ["1330099000", "1330099001"], 23),
    ([63652], ["1360115300", "1360115301", "1360133501"], 22),
    ([41556], ["1360115200", "1360115201", "1360133601"], 22),
    ([41555, 63651], ["1360133501", "1360133901", "1360134201", "1360134301", "1360134302", "1360134303", "1360134304"], 22),
    ([63650, 63016], ["1360133601", "1360134001", "1360134101", "1360134401", "1360134402", "1360134403", "1360134404"], 22),
    ([10249], ["1310025701", "1310025702", "1330108601", "1330108603"], 82),
    ([22145], ["1330108701", "1330108702", "1310025801", "1310025802"], 82),
    ([115154], ["1310025301"], 15),
    ([115153, 115155, 115156], ["1310025401", "1310025402"], 15),
]


def finite(values, minimum, maximum):
    return np.isfinite(values) & (values >= minimum) & (values <= maximum)


def clean_name(value):
    if not isinstance(value, str) or value in {"-", "미상", "없음", "무명도로"}:
        return ""
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", value)).casefold()


def read_layer(path, **args):
    meta, _, wkb, data = read(path, **args)
    return meta, pd.DataFrame(dict(zip(meta["fields"], data))), wkb


def direction_counts(directory, area_bounds):
    # Transform the padded OSM bounding box to the release CRS before filtering.
    from pyogrio import read_info

    link_path = directory / "MOCT_LINK.shp"
    source_crs = read_info(link_path, encoding="CP949")["crs"]
    bbox = Transformer.from_crs(CRS, source_crs, always_xy=True).transform_bounds(*area_bounds)
    bbox = (bbox[0] - 160, bbox[1] - 160, bbox[2] + 160, bbox[3] + 160)
    fields = ["LINK_ID", "F_NODE", "T_NODE", "ROAD_NO", "ROAD_NAME", "ROAD_USE", "REST_VEH", *ATTRIBUTES]
    _, links, wkb = read_layer(link_path, encoding="CP949", columns=fields, bbox=bbox)
    _, nodes, node_wkb = read_layer(directory / "MOCT_NODE.shp", encoding="CP949", columns=["NODE_ID"], bbox=bbox)
    if links["LINK_ID"].duplicated().any() or nodes["NODE_ID"].duplicated().any():
        raise ValueError("Duplicate standard link or node identifiers")
    lines = shapely.from_wkb(wkb)
    nodes = nodes.assign(point=shapely.from_wkb(node_wkb)).set_index("NODE_ID")["point"]
    start, end = shapely.get_point(lines, 0), shapely.get_point(lines, -1)
    node_f, node_t = links["F_NODE"].map(nodes).to_numpy(), links["T_NODE"].map(nodes).to_numpy()
    node_f = np.where(pd.isna(node_f), None, node_f)
    node_t = np.where(pd.isna(node_t), None, node_t)
    forward = shapely.distance(start, node_f) + shapely.distance(end, node_t)
    backward = shapely.distance(start, node_t) + shapely.distance(end, node_f)
    flipped = backward + 1 < forward
    certified = (np.minimum(forward, backward) <= 16) & (np.abs(forward - backward) > 1)
    lines[flipped] = shapely.reverse(lines[flipped])
    in_use = links["ROAD_USE"].eq("0").to_numpy()
    car_allowed = ~links["REST_VEH"].fillna("0").str.contains(r"(?:^|\D)1(?:\D|$)").to_numpy()
    good = certified & in_use & car_allowed
    audit = dict(links_in_query=len(links), certified_active_car_links=int(good.sum()),
                 reversed_to_match_nodes=int((good & flipped).sum()), direction_uncertain_active_links=int((in_use & ~certified).sum()),
                 standard_lane_missing=int((good & ~finite(links["LANES"].to_numpy(), 1, 12)).sum()),
                 standard_speed_missing=int((good & ~finite(links["MAX_SPD"].to_numpy(), 5, 130)).sum()))
    links = links.loc[good].reset_index(drop=True)
    to_metric = Transformer.from_crs(source_crs, CRS, always_xy=True).transform
    return links, shapely.transform(lines[good], to_metric, interleaved=False), audit


def source_speed(tags, direction):
    suffix = "forward" if direction == 1 else "backward"
    directional = tags.get(f"maxspeed:{suffix}")
    value = directional if directional is not None else tags.get("maxspeed", "")
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(km/h|kph|mph)?\s*", str(value), re.IGNORECASE)
    if not match:
        return np.nan
    speed = float(match[1]) * (1.609344 if str(match[2]).lower() == "mph" else 1)
    return speed if 5 <= speed <= 130 else np.nan


def lane_integer(value, min_value=1):
    value = str(value).strip()
    return int(value) if re.fullmatch(r"\d{1,2}", value) and min_value <= int(value) <= 12 else None


def source_lanes(tags, direction, one_way):
    suffix = "forward" if direction == 1 else "backward"
    opposite = "backward" if direction == 1 else "forward"
    explicit = lane_integer(tags.get(f"lanes:{suffix}"))
    if explicit is not None:
        return explicit, "osm_directional"
    total = lane_integer(tags.get("lanes"))
    if total is None:
        return np.nan, "missing"
    if one_way:
        return total, "osm_oneway_total"
    both = lane_integer(tags.get("lanes:both_ways", 0), 0)
    if both is None or total <= both:
        return np.nan, "missing"
    other = lane_integer(tags.get(f"lanes:{opposite}"))
    if other is not None and total - both > other:
        return total - both - other, "osm_derived_from_opposite"
    # An even total on a two-way road is plausible but does not prove symmetry.
    # A standard-link directional lane count takes precedence over this fallback.
    if other is None and (total - both) % 2 == 0:
        return (total - both) // 2, "osm_assumed_symmetric"
    return np.nan, "missing"


def osm_structure(tags):
    if tags.get("tunnel") not in (None, "no", "building_passage"):
        return -1
    if tags.get("bridge") not in (None, "no"):
        return 1
    match = re.fullmatch(r"-?\d+", str(tags.get("layer", "0")))
    return int(np.sign(int(match[0]))) if match else 0


def best_at_samples(osm, lines, tags, std, std_lines):
    tree = shapely.STRtree(std_lines)
    speeds = std["MAX_SPD"].to_numpy()
    lanes = std["LANES"].to_numpy()
    street_names = std["ROAD_NAME"].map(clean_name).to_numpy()
    ranks = std["ROAD_RANK"].fillna("").to_numpy()
    std_type = std["ROAD_TYPE"].map({"001": 1, "003": 1, "002": -1, "004": -1, "000": 0}).fillna(-2).to_numpy(dtype=int)
    std_ramp = std["CONNECT"].eq("1").to_numpy()
    names = np.asarray([clean_name(tag.get("name")) for tag in tags], dtype=object)
    facilities = np.asarray([clean_name(tag.get("bridge:name") or tag.get("tunnel:name")) for tag in tags], dtype=object)
    high = osm["highway"].to_numpy()
    ramp = osm["highway"].str.endswith("_link").to_numpy()
    structure = np.asarray([osm_structure(tag) for tag in tags])
    size = np.clip(np.ceil(shapely.length(lines) / 14).astype(int), 5, 360)
    start_indices = np.r_[0, np.cumsum(size)]
    choices = np.full(start_indices[-1], -1, dtype=int)
    chosen_distance = np.full(start_indices[-1], np.nan)
    ambiguity_count = 0
    for begin in range(0, len(osm), 2400):
        end = min(begin + 2400, len(osm))
        begin_sample, end_sample = start_indices[[begin, end]]
        owner = np.repeat(np.arange(begin, end), size[begin:end])
        distances_local = (np.arange(begin_sample, end_sample) - start_indices[owner] + .5) / size[owner]
        line_sample = lines[owner]
        length = shapely.length(line_sample)
        chainage = distances_local * length
        sample_xy = shapely.line_interpolate_point(line_sample, chainage)
        ov = tangent(line_sample, chainage, length)
        p, j = tree.query(sample_xy, predicate="dwithin", distance=24.0)
        if not len(p):
            continue
        i = owner[p]
        norm_reached = (names[i] == street_names[j]) & (names[i] != "")
        facility_reached = (facilities[i] == street_names[j]) & (facilities[i] != "")
        same_name = norm_reached | facility_reached
        no_name = (names[i] == "") | (street_names[j] == "")
        candidate = std_lines[j]
        point = sample_xy[p]
        separation = shapely.distance(point, candidate)
        direction_at = shapely.line_locate_point(candidate, point)
        sv = tangent(candidate, direction_at, shapely.length(candidate))
        norm = np.linalg.norm(ov[p], axis=1) * np.linalg.norm(sv, axis=1)
        cos = np.divide(np.sum(ov[p] * sv, axis=1), norm, out=np.zeros(len(p)), where=norm > 0)

        grade_OK = (structure[i] == std_type[j]) | (ramp[i] & std_ramp[j] & (std_type[j] >= -1) & (structure[i] * std_type[j] >= 0))
        ramp_OK = (ramp[i] == std_ramp[j]) | (ramp[i] & same_name & (separation <= 6))
        local = np.isin(high[i], list(LOCAL))
        hierarchy_OK = (~local | ~np.isin(ranks[j], ["101", "102", "103", "105", "106"])) & ((high[i] != "motorway") | (ranks[j] == "101"))
        unnamed_limit = np.where(local, 5.5, np.where(ramp[i], 9, 8))
        same_limit = np.where(local, 11, 22)
        ok = (cos >= .88) & grade_OK & ramp_OK & hierarchy_OK & ((same_name & (separation <= same_limit)) |
              (no_name & (separation <= unnamed_limit)))
        p, j, separation, cos, same_name = (a[ok] for a in (p, j, separation, cos, same_name))
        if not len(p):
            continue
        score = separation + 12 * (1 - cos) + 3 * ~same_name
        order = np.lexsort((j, score, p))
        p, j, separation, score = (a[order] for a in (p, j, separation, score))
        first = np.r_[True, p[1:] != p[:-1]]
        chosen = j[first]
        minimum = score[first]
        best_dist = separation[first]
        sample = p[first]
        group = np.cumsum(first) - 1
        other_attributes = (lanes[j] != lanes[chosen[group]]) | (speeds[j] != speeds[chosen[group]])
        bad = (~first) & other_attributes & ((score - minimum[group]) < 2.0)
        ambiguous = np.unique(group[bad])
        ambiguity_count += len(ambiguous)
        chosen[ambiguous] = -1
        best_dist[ambiguous] = np.nan
        choices[begin_sample + sample] = chosen
        chosen_distance[begin_sample + sample] = best_dist
    return choices, chosen_distance, start_indices, ambiguity_count


def tangent(lines, distance, lengths):
    return (shapely.get_coordinates(shapely.line_interpolate_point(lines, np.minimum(distance + 3, lengths))) -
            shapely.get_coordinates(shapely.line_interpolate_point(lines, np.maximum(distance - 3, 0))))


def review_bridge_matches(osm, shape, std, std_shape, original, distances, offsets):
    road_index = {edge: i for i, edge in enumerate(osm["edge_id"])}
    standard_index = {link: i for i, link in enumerate(std["LINK_ID"])}
    checked = np.zeros(len(osm), dtype=bool)
    allowed_p90 = np.full(len(osm), 18.0)
    for edge_ids, allowed, max_separation in REVIEWED_CORRIDORS:
        i_std = np.array([standard_index[link] for link in allowed if link in standard_index], dtype=int)
        if i_std.size == 0:
            continue
        geometries = std_shape[i_std]
        for edge in edge_ids:
            i = road_index[edge]
            a, b = offsets[i:i + 2]
            line = shape[i]
            len_m = line.length
            step = (np.arange(b - a) + .5) * len_m / (b - a)
            points = shapely.line_interpolate_point(line, step)
            road_vectors = tangent(np.repeat(line, len(step)), step, np.full(len(step), len_m))
            tiled_lines = np.tile(geometries, len(step))
            tiled_points = np.repeat(points, len(geometries))
            at = shapely.line_locate_point(tiled_lines, tiled_points)
            its_vectors = tangent(tiled_lines, at, shapely.length(tiled_lines))
            headings = np.repeat(road_vectors, len(geometries), axis=0)
            norms = np.linalg.norm(its_vectors, axis=1) * np.linalg.norm(headings, axis=1)
            alignment = np.divide(np.sum(its_vectors * headings, axis=1), norms, out=np.zeros(len(at)), where=norms > 0)
            offset = shapely.distance(tiled_lines, tiled_points).reshape(len(step), -1)
            score = np.where(alignment.reshape(offset.shape) >= .87, offset, np.inf)
            pos = score.argmin(axis=1)
            best = score[np.arange(len(pos)), pos]
            passable = best <= max_separation
            if passable.mean() < .80:
                continue
            original[a:b] = np.where(passable, i_std[pos], -1)
            distances[a:b] = np.where(passable, best, np.nan)
            checked[i] = True
            allowed_p90[i] = max_separation
    return checked, allowed_p90


def summarize_matches(choices, distances, offsets, std, geometry, reviewed, max_p90):
    std_speed = std["MAX_SPD"].to_numpy()
    std_lanes = std["LANES"].to_numpy()
    std_f = std["F_NODE"].to_numpy()
    std_t = std["T_NODE"].to_numpy()
    source_ids = std["LINK_ID"].to_numpy()
    source_name = std["ROAD_NAME"].to_numpy()
    standard_rank = std["ROAD_RANK"].to_numpy()
    standard_type = std["ROAD_TYPE"].to_numpy()
    start = shapely.get_point(geometry, 0)
    end = shapely.get_point(geometry, -1)
    rows = []
    for i, (a, b) in enumerate(zip(offsets, offsets[1:])):
        j = choices[a:b]
        chosen = j[j >= 0]
        share = len(chosen) / len(j)
        path = chosen[np.r_[True, chosen[1:] != chosen[:-1]]] if len(chosen) else chosen
        connected = True
        if len(path) > 1:
            u, v = path[:-1], path[1:]
            adjacent = (std_t[u] == std_f[v]) | (shapely.distance(end[u], start[v]) <= 12)
            connected = bool(adjacent.all())
        record = dict(its_match_status="insufficient_coverage", its_match_method="reviewed_corridor" if reviewed[i] else "automatic",
                      its_coverage=share,
                      its_p90_offset_m=np.nan, its_source_links=None, its_dominant_link=None, its_road_name=None,
                      its_road_rank=None, its_road_type=None, its_speed_kph=np.nan, its_lanes=np.nan,
                      its_speed_varies=0, its_lanes_vary=0)
        if len(chosen):
            main = Counter(chosen).most_common(1)[0][0]
            p90 = float(np.nanpercentile(distances[a:b], 90))
            record.update(its_p90_offset_m=p90, its_source_links="|".join(dict.fromkeys(source_ids[path])),
                          its_dominant_link=source_ids[main], its_road_name=source_name[main],
                          its_road_rank=standard_rank[main], its_road_type=standard_type[main])
            if share >= .80 and p90 <= max_p90[i]:
                record["its_match_status"] = "accepted" if connected else "discontinuous"
                if connected:
                    speed = std_speed[chosen]
                    lane = std_lanes[chosen]
                    speed = speed[finite(speed, 5, 130)]
                    lane = lane[finite(lane, 1, 12)]
                    if len(speed) / len(j) >= .80:
                        record["its_speed_kph"] = 1 / np.mean(1.0 / speed)
                        record["its_speed_varies"] = int(speed.min() != speed.max())
                    if len(lane) / len(j) >= .80:
                        record["its_lanes"] = float(np.mean(lane))
                        record["its_lanes_vary"] = int(lane.min() != lane.max())
        rows.append(record)
    return pd.DataFrame(rows)


def apply_values(osm, tags, match):
    osm = pd.concat([osm.drop(columns="osm_tags"), match], axis=1)
    speed = np.asarray([source_speed(t, d) for t, d in zip(tags, osm["osm_direction"])])
    lane_values, lane_source = zip(*(source_lanes(t, d, n) for t, d, n in zip(tags, osm["osm_direction"], osm["oneway"])))
    osm["osm_speed_kph"] = speed
    osm["osm_lanes_direction"] = lane_values
    lane_source = np.asarray(lane_source, dtype=object)
    valid_speed = np.isfinite(speed)
    strong_lanes = ~np.isin(lane_source, ["missing", "osm_assumed_symmetric"])
    with_std_speed = osm["its_speed_kph"].notna().to_numpy()
    with_std_lanes = osm["its_lanes"].notna().to_numpy()
    osm["speed_kph"] = np.where(valid_speed, speed, osm["its_speed_kph"])
    osm["speed_source"] = np.where(valid_speed, "osm_tag", np.where(with_std_speed, "its_match", "unfilled"))
    osm["lanes_direction"] = np.where(strong_lanes, lane_values, np.where(with_std_lanes, osm["its_lanes"], lane_values))
    osm["lanes_source"] = np.where(strong_lanes, lane_source, np.where(with_std_lanes, "its_match", lane_source))
    # The released links carry the bidirectional four-lane total in both directions
    # on this facility. The city inventory identifies it as four lanes in total.
    yeongdo = osm["edge_id"].isin(YEONGDO_VIADUCT)
    osm.loc[yeongdo, "lanes_direction"] = 2.0
    osm.loc[yeongdo, "lanes_source"] = "busan_facility_verified"
    # The connected outbound/inbound ITS bridge spans each report two lanes.
    # Apply those verified directional counts where OSM instead allocates 3/1.
    namhang = osm["edge_id"].isin(NAMHANG_SPAN) & osm["its_match_status"].eq("accepted") & osm["its_lanes"].eq(2)
    if namhang.sum() != len(NAMHANG_SPAN):
        raise ValueError("The reviewed Namhang bridge directional lane counts could not be reproduced")
    osm.loc[namhang, "lanes_direction"] = osm.loc[namhang, "its_lanes"]
    osm.loc[namhang, "lanes_source"] = "its_match"

    references = {}
    for highway, group in osm.groupby("highway", sort=True):
        strong_speed = group.dropna(subset=["speed_kph"])
        strong_lane = group[~group["lanes_source"].isin(["missing", "osm_assumed_symmetric"])]
        # Use the median across source OSM ways rather than favoring ways cut into many links.
        speed_by_way = strong_speed.groupby("osm_way_id")["speed_kph"].median()
        lane_by_way = strong_lane.groupby("osm_way_id")["lanes_direction"].median()
        observed_median = len(speed_by_way) >= 15
        class_speed = float(speed_by_way.median()) if observed_median else LIMIT_DEFAULTS[highway]
        class_lane = float(lane_by_way.median()) if len(lane_by_way) >= 15 else None
        missing = group["speed_kph"].isna()
        indices = group.index[missing]
        osm.loc[indices, "speed_kph"] = class_speed
        osm.loc[indices, "speed_source"] = "class_median" if observed_median else "class_assumption"
        references[highway] = dict(speed_kph=class_speed, speed_reference_way_count=len(speed_by_way),
                                   lanes_per_direction=class_lane, lane_reference_way_count=len(lane_by_way),
                                   grade_factor=GRADE_FACTOR.get(highway.removesuffix("_link"), 1.10))

    base_lane = osm["highway"].map({key: item["lanes_per_direction"] for key, item in references.items()})
    lane_factor = np.clip((base_lane / osm["lanes_direction"]) ** .15, .85, 1.20).fillna(1.0)
    osm["lane_factor"] = lane_factor
    osm["grade_factor"] = osm["highway"].map({key: item["grade_factor"] for key, item in references.items()})
    osm["speed_only_seconds"] = 3.6 * osm["length_m"] / osm["speed_kph"]
    osm["generalized_seconds"] = osm["speed_only_seconds"] * osm["lane_factor"] * osm["grade_factor"]
    if not finite(osm["speed_kph"].to_numpy(), 5, 130).all() or not np.isfinite(osm["generalized_seconds"]).all() or not (osm["generalized_seconds"] > 0).all():
        raise ValueError("Invalid cost after attribute completion")
    return osm, references


def source_summary(roads, scope):
    selected = roads.loc[scope]
    counts = dict(edges=len(selected), total_length_km=float(selected["length_m"].sum() / 1000),
                  match_status={str(k): int(v) for k, v in selected["its_match_status"].value_counts().items()},
                  osm_raw_speed_missing=int(selected["osm_speed_kph"].isna().sum()),
                  osm_raw_lane_missing=int(selected["osm_lanes_direction"].isna().sum()))
    for field in ("speed_source", "lanes_source"):
        groups = selected.groupby(field)["length_m"].agg(["count", "sum"])
        counts[field] = {key: dict(edges=int(row["count"]), km=float(row["sum"] / 1000)) for key, row in groups.iterrows()}
    return counts


def audit(directory, archive):
    fields = ["edge_id", "u", "v", "key", "osm_way_id", "length_m", "name", "highway", "oneway", "osm_direction", "osm_tags"]
    _, osm, wkb = read_layer(BASE, layer="road_edges", columns=fields)
    shape = shapely.transform(shapely.from_wkb(wkb), OSM_TO_METRIC, interleaved=False)
    bounds = shapely.total_bounds(shape) + np.array([-60, -60, 60, 60])
    tags = [json.loads(value) for value in osm["osm_tags"]]
    std, std_shape, qa = direction_counts(directory, bounds)
    print(f"Direction and use verified for {len(std):,} ITS links near Busan", flush=True)
    j, distances, offsets, ambiguous = best_at_samples(osm, shape, tags, std, std_shape)
    print(f"Checked {len(j):,} OSM geometry samples, omitting {ambiguous:,} with different plausible attributes", flush=True)
    reviewed, max_p90 = review_bridge_matches(osm, shape, std, std_shape, j, distances, offsets)
    match = summarize_matches(j, distances, offsets, std, std_shape, reviewed, max_p90)
    roads, references = apply_values(osm, tags, match)
    scopes = {"all_roads": np.ones(len(roads), dtype=bool),
              "major_arterial_and_expressway": roads["highway"].isin(["motorway", "trunk", "primary"])}
    report = dict(source=SOURCE_URL, release_date=SOURCE_DAY, zip_sha256=None, direction_audit=qa,
                  geometry_samples=len(j), ambiguous_attribute_samples=ambiguous,
                  reviewed_bridge_matches=int((reviewed & roads["its_match_status"].eq("accepted")).sum()),
                  yeongdo_lane_reconciliation={"edges": sorted(YEONGDO_VIADUCT), "lanes_per_direction": 2, "source": YEONGDO_FACILITY_SOURCE},
                  namhang_lane_reconciliation={"edges": sorted(NAMHANG_SPAN), "lanes_per_direction": 2, "source": SOURCE_URL},
                  all_generalized_costs_positive_and_finite=True, lanes_without_value=int(roads["lanes_direction"].isna().sum()),
                  meaningful_speed_conflicts=int(((roads["osm_speed_kph"] - roads["its_speed_kph"]).abs() >= 10).sum()),
                  meaningful_lane_conflicts=int(((roads["osm_lanes_direction"] - roads["its_lanes"]).abs() >= 1).sum()),
                  effective_speed_range_kph={"min": float(roads["speed_kph"].min()), "max": float(roads["speed_kph"].max())},
                  lane_factor_range=[float(roads["lane_factor"].min()), float(roads["lane_factor"].max())],
                  sources_by_scope={name: source_summary(roads, scope) for name, scope in scopes.items()},
                  class_references=references, by_highway={name: source_summary(roads, roads["highway"].eq(name)) for name in references})
    if archive:
        with archive.open("rb") as stream:
            report["zip_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    temp = OUTPUT.with_name(OUTPUT.stem + ".building.gpkg")
    temp.unlink(missing_ok=True)
    write(temp, wkb, [roads[field].to_numpy() for field in roads], list(roads.columns),
          layer="edge_cost_audit", driver="GPKG", crs="EPSG:4326", geometry_type="LineString", nan_as_null=True)
    temp.replace(OUTPUT)
    OUTPUT.with_suffix(".qa.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["sources_by_scope"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("--source-zip", type=Path)
    args = parser.parse_args()
    audit(args.release, args.source_zip)
