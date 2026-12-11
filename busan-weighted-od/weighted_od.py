"""Prepare and report the population-to-workplace weighted Busan OD analysis."""

import argparse
from collections import defaultdict
from contextlib import closing
import csv
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from pyogrio.raw import read, write


def connect(path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=True)
    with connect(args.roads) as db:
        db.execute("ATTACH DATABASE ? AS costs", (args.costs.resolve().as_uri() + "?mode=ro",))
        edges = db.execute("""SELECT r.edge_id,r.u,r.v,r.osm_way_id,r.length_m,c.generalized_seconds
            FROM road_edges r LEFT JOIN costs.edge_cost_audit c USING(edge_id,u,v,key)
            ORDER BY r.edge_id""").fetchall()
    index = {row[0]: i for i, row in enumerate(edges)}
    if not edges or len(index) != len(edges):
        raise ValueError("Expected one cost record per directed road edge")
    nodes = {node: i for i, node in enumerate(sorted({node for row in edges for node in row[1:3]}))}
    by_way = defaultdict(list)
    length_mm = []
    for i, (_, u, v, way, length, cost) in enumerate(edges):
        if cost is None or not math.isfinite(cost) or cost <= 0:
            raise ValueError(f"Invalid cost for edge {edges[i][0]}")
        length_mm.append(max(1, round(length * 1000)))
        by_way[u, v, way].append(i)
    with (args.output / "graph.tsv").open("w", newline="", encoding="ascii") as graph:
        out = csv.writer(graph, delimiter="\t", lineterminator="\n")
        for i, (_, u, v, way, length, cost) in enumerate(edges):
            backward = by_way.get((v, u, way), ())
            reverse = -1
            if u != v and len(backward) == len(by_way[u, v, way]) == 1:
                if abs(edges[backward[0]][4] - length) < 1e-7:
                    reverse = backward[0]
            out.writerow((nodes[u], nodes[v], max(1, round(cost * 1_000_000)), reverse, length_mm[i]))

    if args.existing_od:
        with connect(args.existing_od) as db:
            pairs = db.execute("""SELECT od_id,origin_edge_id,origin_edge_fraction,
                destination_edge_id,destination_edge_fraction FROM weighted_od ORDER BY od_id LIMIT ?""",
                               (args.samples,)).fetchall()
    else:
        def load_points(path, layer, id_field):
            with connect(path) as db:
                return db.execute(f"SELECT edge_id,edge_fraction FROM {layer} ORDER BY {id_field} LIMIT ?",
                                  (args.samples,)).fetchall()

        origins = load_points(args.origins, "origins_snapped_to_roads", "origin_id")
        destinations = load_points(args.destinations, "destinations_snapped_to_roads", "destination_id")
        pairs = [(i, *o, *d) for i, (o, d) in enumerate(zip(origins, destinations, strict=True), 1)]
    if [row[0] for row in pairs] != list(range(1, args.samples + 1)):
        raise ValueError("Expected complete and consecutive weighted OD IDs")
    with (args.output / "weighted.tsv").open("w", newline="", encoding="ascii") as points:
        out = csv.writer(points, delimiter="\t", lineterminator="\n")
        for _, o_edge, o_fraction, d_edge, d_fraction in pairs:
            if not (0 <= o_fraction <= 1 and 0 <= d_fraction <= 1):
                raise ValueError("OD positions must be fractions within the matched links")
            o, d = index[o_edge], index[d_edge]
            out.writerow((o, round(o_fraction * length_mm[o]), d, round(d_fraction * length_mm[d])))
    pd.DataFrame(pairs, columns=["od_id", "origin_edge_id", "origin_edge_fraction",
                                "destination_edge_id", "destination_edge_fraction"]).to_csv(
        args.output / "weighted_anchors.csv", index=False)
    pd.DataFrame({"edge_id": list(index)}).to_csv(args.output / "edge_index.csv", index=False)


def rank(values, observed):
    result = np.zeros(len(values), dtype=np.int32)
    selected = np.flatnonzero(observed)
    keys = np.round(values[selected], 12)
    order = np.argsort(-keys, kind="stable")
    if len(order):
        ranked = keys[order]
        starts = np.r_[True, ranked[1:] != ranked[:-1]]
        result[selected[order]] = np.maximum.accumulate(np.where(starts, np.arange(1, len(order) + 1), 0))
    return result


def report(args):
    folder = args.output
    scores = pd.read_csv(folder / "weighted_engine_edges.csv")
    paths = pd.read_csv(folder / "weighted_engine_od.csv")
    anchors = pd.read_csv(folder / "weighted_anchors.csv", float_precision="round_trip")
    od = paths.merge(anchors, on="od_id", validate="one_to_one")
    valid = od["status"].isin(("finite", "no_alternative"))
    finite = od["status"].eq("finite")
    if not (len(od) == len(paths) == len(anchors) and valid.any()):
        raise ValueError("Expected one result per OD pair and at least one routable OD")
    if not (od.loc[finite, "l2_us"] >= od.loc[finite, "l1_us"]).all():
        raise ValueError("Second path cost cannot be below the shortest path cost")
    od["l1_generalized_s"] = od["l1_us"] / 1_000_000
    od["l2_generalized_s"] = od["l2_us"] / 1_000_000
    od["force_ratio_finite"] = od["l2_us"] / od["l1_us"]
    od["force_is_infinite"] = od["status"].eq("no_alternative").astype(int)
    od.drop(columns=["l1_us", "l2_us"]).to_csv(folder / "weighted_od.csv", index=False)

    meta, _, geometry, values = read(args.roads, layer="road_edges",
                                      columns=["edge_id", "u", "v", "length_m", "name", "highway"])
    roads = pd.DataFrame(dict(zip(meta["fields"], values)))
    order = roads["edge_id"].argsort().to_numpy()
    roads = roads.iloc[order].reset_index(drop=True)
    edge_ids = pd.read_csv(folder / "edge_index.csv")["edge_id"]
    if not (np.array_equal(roads["edge_id"], edge_ids)
            and np.array_equal(scores["edge_index"], np.arange(len(roads)))):
        raise ValueError("Routing results do not match the ordered road network")
    support = scores["od_support"].to_numpy()
    infinite = scores["no_alternative_od"].to_numpy()
    finite_count = support - infinite
    finite_mean = np.divide(scores["finite_force_sum"].to_numpy(), finite_count,
                            out=np.full(len(roads), np.nan), where=finite_count > 0)
    between = scores["betweenness_sum"].to_numpy() / valid.sum()
    roads["od_support"] = support
    roads["betweenness"] = between
    roads["rank_betweenness"] = rank(between, support > 0)
    roads["forcedness_is_infinite"] = (infinite > 0).astype(int)
    roads["forcedness"] = np.where(infinite > 0, np.nan, finite_mean)
    roads["rank_forcedness"] = rank(np.where(infinite > 0, np.inf, finite_mean), support > 0)
    roads["force_finite_mean"] = finite_mean
    roads["force_finite_od"] = finite_count
    roads["force_no_alternative_od"] = infinite
    roads["force_equal_alternative_od"] = scores["equal_alternative_od"]
    temp = folder / "weighted_edge_scores.building.gpkg"
    temp.unlink(missing_ok=True)
    write(temp, geometry[order], [col.to_numpy() for _, col in roads.items()], list(roads),
          layer="weighted_edge_scores", driver="GPKG", crs=meta["crs"],
          geometry_type="LineString", nan_as_null=True)
    temp.replace(folder / "weighted_edge_scores.gpkg")
    stats = {"od_outcomes": od["status"].value_counts().to_dict(), "network_edges": len(roads),
             "network_km": roads["length_m"].sum() / 1000, "metric_cutoffs": {}}
    for metric in ("betweenness", "forcedness"):
        ranks = roads[f"rank_{metric}"]
        stats["metric_cutoffs"][metric] = {}
        for pct in (1, 5):
            top = (ranks > 0) & (ranks <= math.ceil((ranks > 0).sum() * pct / 100))
            length = roads.loc[top, "length_m"].sum()
            stats["metric_cutoffs"][metric][f"top_{pct}pct"] = {
                "edges": int(top.sum()), "km": length / 1000,
                "network_length_pct": 100 * length / roads["length_m"].sum()}
    (folder / "weighted_summary.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "report"))
    parser.add_argument("--roads", type=Path, default=Path("busan_osm_20261210.gpkg"))
    parser.add_argument("--costs", type=Path, default=Path("busan_edge_costs_its_20261201.gpkg"))
    parser.add_argument("--origins", type=Path, default=Path("busan_origin_weights_202611.gpkg"))
    parser.add_argument("--destinations", type=Path, default=Path("busan_destination_weights_2024.gpkg"))
    parser.add_argument("--existing-od", type=Path)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.samples <= 0:
        parser.error("--samples must be positive")
    (prepare if args.stage == "prepare" else report)(args)
