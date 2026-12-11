"""Build a directed Busan road GeoPackage from a Geofabrik OSM PBF.

Dependencies: osmium, shapely, pyproj, networkx, numpy, pyogrio.
Usage: python build_busan_osm.py INPUT.osm.pbf OUTPUT.gpkg
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import networkx as nx
import numpy as np
import osmium
from pyogrio.raw import write
from pyproj import Geod
import shapely
from shapely.geometry import LineString, Point, Polygon


BUSAN_RELATION = 2396450
CAR_HIGHWAYS = {
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
    "unclassified", "residential", "living_street", "service", "road", "track",
}
GEOD = Geod(ellps="WGS84")


def city_boundary(source):
    processor = osmium.FileProcessor(source, osmium.osm.RELATION)
    for relation in processor:
        if relation.id == BUSAN_RELATION:
            tags = dict(relation.tags)
            members = {m.ref: m.role for m in relation.members if m.type == "w"}
            break
    else:
        raise ValueError(f"Missing Busan boundary relation {BUSAN_RELATION}")

    groups = defaultdict(list)
    maritime = 0
    seen = set()
    processor = osmium.FileProcessor(source, osmium.osm.NODE | osmium.osm.WAY).with_locations()
    processor.with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
    for way in processor:
        role = members.get(way.id)
        if role not in {"outer", "inner", ""}:
            continue
        groups[role or "outer"].append(LineString([(node.lon, node.lat) for node in way.nodes]))
        seen.add(way.id)
        maritime += way.tags.get("maritime") == "yes"
    if seen != {ref for ref, role in members.items() if role in {"outer", "inner", ""}}:
        raise ValueError("Source has incomplete boundary geometry")

    polygons = {}
    for role in ("outer", "inner"):
        if not groups[role]:
            polygons[role] = []
            continue
        rings = shapely.get_parts(shapely.line_merge(shapely.MultiLineString(groups[role])))
        if any(not ring.is_ring for ring in rings):
            raise ValueError(f"Busan {role} boundary has unclosed or invalid rings")
        polygons[role] = [Polygon(ring.coords) for ring in rings]
    boundary = shapely.union_all(polygons["outer"]).difference(shapely.union_all(polygons["inner"]))
    if boundary.is_empty or not boundary.is_valid or boundary.geom_type not in {"Polygon", "MultiPolygon"}:
        raise ValueError("Invalid Busan boundary polygon")
    return boundary, tags, maritime


def vehicle_access(tags):
    for key in ("motorcar", "motor_vehicle", "vehicle", "access"):
        if tags.get(key):
            return tags[key]
    return None


def vehicle_directions(tags):
    oneway = tags.get("oneway:motorcar") or tags.get("oneway:motor_vehicle") or tags.get("oneway:vehicle") or tags.get("oneway")
    if oneway == "-1":
        return (-1,)
    if oneway in {"yes", "1", "true"}:
        return (1,)
    if oneway in {"no", "0", "false"}:
        return (1, -1)
    if tags.get("junction") in {"roundabout", "circular"} or tags["highway"] in {"motorway", "motorway_link"}:
        return (1,)
    return (1, -1)


def candidate_ways(source, boundary):
    shapely.prepare(boundary)
    xmin, ymin, xmax, ymax = boundary.bounds
    candidates = []
    node_way_count = Counter()
    processor = osmium.FileProcessor(source, osmium.osm.NODE | osmium.osm.WAY).with_locations()
    processor.with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
    processor.with_filter(osmium.filter.KeyFilter("highway"))
    for way in processor:
        if way.tags.get("highway") not in CAR_HIGHWAYS or way.tags.get("area") == "yes":
            continue
        tags = dict(way.tags)
        if vehicle_access(tags) in {"no", "private", "agricultural", "forestry", "emergency"}:
            continue
        nodes = [(node.ref, (node.lon, node.lat)) for node in way.nodes if node.location.valid()]
        if len(nodes) < 2 or len(nodes) != len(way.nodes):
            continue
        x, y = zip(*(coordinate for _, coordinate in nodes))
        if max(x) < xmin or min(x) > xmax or max(y) < ymin or min(y) > ymax:
            continue
        line = LineString([coordinate for _, coordinate in nodes])
        if line.length and boundary.intersects(line):
            candidates.append((way.id, nodes, tags))
            node_way_count.update(node_id for node_id, _ in nodes)
    return candidates, node_way_count


def road_sections(nodes, counts):
    start = 0
    for end in range(1, len(nodes)):
        if end == len(nodes) - 1 or counts[nodes[end][0]] > 1:
            if nodes[start][0] == nodes[end][0] and end - start > 1:
                middle = (start + end) // 2
                yield nodes[start:middle + 1]
                yield nodes[middle:end + 1]
            else:
                yield nodes[start:end + 1]
            start = end


def clipped_parts(line, boundary):
    if boundary.covers(line):
        yield line
        return
    for part in shapely.get_parts(line.intersection(boundary)):
        if part.geom_type == "LineString" and part.length > 0:
            ends = (line.project(Point(part.coords[0])), line.project(Point(part.coords[-1])))
            yield part if ends[0] < ends[1] else shapely.reverse(part)


def make_network(ways, counts, boundary):
    edges = []
    coordinates = {}
    synthetic = {}
    graph = nx.MultiDiGraph()

    def endpoint_id(way_id, xy, node):
        if xy == node[1]:
            return node[0]
        key = (way_id, xy)
        return synthetic.setdefault(key, -len(synthetic) - 1)

    for way_id, nodes, tags in ways:
        directions = vehicle_directions(tags)
        for section in road_sections(nodes, counts):
            line = LineString([xy for _, xy in section])
            for part in clipped_parts(line, boundary):
                length = GEOD.geometry_length(part)
                if length <= 0:
                    continue
                first = endpoint_id(way_id, part.coords[0], section[0])
                last = endpoint_id(way_id, part.coords[-1], section[-1])
                coordinates[first] = part.coords[0]
                coordinates[last] = part.coords[-1]
                for direction in directions:
                    u, v = (first, last) if direction == 1 else (last, first)
                    geometry = part if direction == 1 else shapely.reverse(part)
                    key = graph.number_of_edges(u, v)
                    graph.add_edge(u, v, key=key)
                    directional = "forward" if direction == 1 else "backward"
                    edges.append({
                        "edge_id": len(edges) + 1, "u": u, "v": v, "key": key, "osm_way_id": way_id,
                        "length_m": length, "osm_direction": direction, "name": tags.get("name"),
                        "highway": tags["highway"], "oneway": int(len(directions) == 1),
                        "lanes": tags.get("lanes"), "lanes_direction": tags.get(f"lanes:{directional}"),
                        "maxspeed": tags.get("maxspeed"), "maxspeed_direction": tags.get(f"maxspeed:{directional}"),
                        "bridge": tags.get("bridge"), "tunnel": tags.get("tunnel"),
                        "access": vehicle_access(tags), "osm_tags": json.dumps(tags, ensure_ascii=False, sort_keys=True),
                        "geometry": geometry,
                    })
    return edges, coordinates, graph


def write_layer(path, layer, records, geometry_type, append):
    fields = [field for field in records[0] if field != "geometry"]
    write(path, shapely.to_wkb([record["geometry"] for record in records]),
          [np.asarray([record[field] for record in records]) for field in fields], fields,
          layer=layer, driver="GPKG", geometry_type=geometry_type, crs="EPSG:4326", append=append)


def build(source, output):
    boundary, tags, maritime = city_boundary(source)
    print(f"Boundary ready, {maritime} maritime members, bounds {boundary.bounds}", flush=True)
    ways, counts = candidate_ways(source, boundary)
    print(f"Read {len(ways):,} candidate road ways", flush=True)
    edges, coordinates, graph = make_network(ways, counts, boundary)
    components = sorted(nx.weakly_connected_components(graph), key=len, reverse=True)
    component_id = {node: i for i, component in enumerate(components, 1) for node in component}
    for edge in edges:
        edge["weak_component"] = component_id[edge["u"]]
    nodes = [{"node_id": node, "osm_node_id": str(node) if node > 0 else None,
              "boundary_cut": int(node < 0), "weak_component": component_id[node], "geometry": Point(xy)}
             for node, xy in coordinates.items()]

    temporary = output.with_name(output.stem + ".building.gpkg")
    if temporary.exists():
        temporary.unlink()
    write_layer(temporary, "busan_boundary", [{"osm_relation_id": BUSAN_RELATION,
                "source_pbf": source.name, "name": tags["name"], "maritime_members": maritime,
                "geometry": shapely.MultiPolygon(shapely.get_parts(boundary))}], "MultiPolygon", False)
    write_layer(temporary, "road_nodes", nodes, "Point", True)
    write_layer(temporary, "road_edges", edges, "LineString", True)
    temporary.replace(output)

    named_bridges = defaultdict(lambda: {"edges": 0, "outside_main_component": 0})
    for edge in edges:
        if edge["bridge"] not in (None, "no") and edge["name"]:
            record = named_bridges[edge["name"]]
            record["edges"] += 1
            record["outside_main_component"] += edge["weak_component"] != 1
    summary = {
        "source_pbf": source.name, "maritime_boundary_members": maritime,
        "nodes": len(nodes), "edges": len(edges), "osm_road_ways": len({edge["osm_way_id"] for edge in edges}),
        "boundary_cut_nodes": sum(node["boundary_cut"] for node in nodes),
        "weak_components": len(components), "main_component_nodes": len(components[0]),
        "main_component_edges": sum(edge["weak_component"] == 1 for edge in edges),
        "edges_missing_lanes": sum(not (edge["lanes"] or edge["lanes_direction"]) for edge in edges),
        "edges_missing_maxspeed": sum(not (edge["maxspeed"] or edge["maxspeed_direction"]) for edge in edges),
        "bridge_edges": sum(edge["bridge"] not in (None, "no") for edge in edges),
        "named_bridges": dict(sorted(named_bridges.items())),
    }
    output.with_suffix(".qa.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "named_bridges"}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.source, args.output)
