#!/usr/bin/env python3
import os
import time
import argparse
import xml.etree.ElementTree as ET

import numpy as np
import yaml
import trimesh

import meshcat
import meshcat.geometry as g
import meshcat.transformations as tf


def _load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _resolve_mesh_path(filename: str, asset_root: str) -> str:
    # URDF mesh filename can be: package://..., file://..., relative, absolute
    if filename.startswith("file://"):
        filename = filename[len("file://"):]
    if filename.startswith("package://"):
        filename = filename[len("package://"):]
        filename = filename.lstrip("/")

    if os.path.isabs(filename):
        return filename
    return os.path.normpath(os.path.join(asset_root, filename))


def _rpy_to_matrix(rpy):
    r, p, y = rpy
    return trimesh.transformations.euler_matrix(r, p, y, axes="sxyz")


def _parse_origin(elem):
    # returns 4x4 transform
    T = np.eye(4)
    if elem is None:
        return T
    xyz_str = elem.get("xyz", "0 0 0")
    rpy_str = elem.get("rpy", "0 0 0")
    xyz = np.array([float(x) for x in xyz_str.split()], dtype=float)
    rpy = np.array([float(x) for x in rpy_str.split()], dtype=float)
    R = _rpy_to_matrix(rpy)
    R[:3, 3] = xyz
    return R


def _load_link_geometry(link_elem, asset_root, prefer_collision=True):
    """
    Load and merge all geometries under <collision> or <visual> for this link.
    Returns a trimesh.Trimesh in link frame.
    """
    tag = "collision" if prefer_collision else "visual"
    geoms = link_elem.findall(tag)
    if len(geoms) == 0:
        geoms = link_elem.findall("visual") if prefer_collision else link_elem.findall("collision")
        if len(geoms) == 0:
            return None

    meshes = []
    for g_elem in geoms:
        origin_T = _parse_origin(g_elem.find("origin"))
        geom = g_elem.find("geometry")
        if geom is None:
            continue

        mesh_node = geom.find("mesh")
        box_node = geom.find("box")
        cyl_node = geom.find("cylinder")
        sph_node = geom.find("sphere")

        if mesh_node is not None:
            filename = mesh_node.get("filename")
            if filename is None:
                continue
            scale_str = mesh_node.get("scale", "1 1 1")
            scale = np.array([float(x) for x in scale_str.split()], dtype=float)

            mesh_path = _resolve_mesh_path(filename, asset_root)
            if not os.path.exists(mesh_path):
                print(f"[WARN] Mesh not found: {mesh_path}")
                continue

            m = trimesh.load(mesh_path, force="mesh")
            S = np.eye(4)
            S[0, 0], S[1, 1], S[2, 2] = float(scale[0]), float(scale[1]), float(scale[2])
            m.apply_transform(S)
            m.apply_transform(origin_T)
            meshes.append(m)

        elif box_node is not None:
            size = np.array([float(x) for x in box_node.get("size").split()], dtype=float)
            m = trimesh.creation.box(extents=size)
            m.apply_transform(origin_T)
            meshes.append(m)

        elif cyl_node is not None:
            radius = float(cyl_node.get("radius"))
            length = float(cyl_node.get("length"))
            m = trimesh.creation.cylinder(radius=radius, height=length, sections=32)
            m.apply_transform(origin_T)
            meshes.append(m)

        elif sph_node is not None:
            radius = float(sph_node.get("radius"))
            m = trimesh.creation.icosphere(subdivisions=3, radius=radius)
            m.apply_transform(origin_T)
            meshes.append(m)

    if len(meshes) == 0:
        return None
    if len(meshes) == 1:
        return meshes[0]
    return trimesh.util.concatenate(meshes)


def _mesh_to_meshcat_geom(mesh: trimesh.Trimesh):
    # meshcat(你这个版本)要求 vertices: (N,3), faces: (M,3)
    if mesh is None:
        return None

    # 有些 trimesh 可能不是纯三角面，强制三角化更稳
    if mesh.faces is None or (hasattr(mesh.faces, "shape") and mesh.faces.shape[1] != 3):
        mesh = mesh.triangulate()

    V = np.asarray(mesh.vertices, dtype=np.float32)
    F = np.asarray(mesh.faces, dtype=np.int32)

    # 兼容：如果某些版本/数据给成了 (3,N)，就转回 (N,3)
    if V.ndim == 2 and V.shape[0] == 3 and V.shape[1] != 3:
        V = V.T

    if V.ndim != 2 or V.shape[1] != 3:
        raise ValueError(f"Bad vertices shape: {V.shape}, expected (N,3)")

    if F.ndim != 2 or F.shape[1] != 3:
        raise ValueError(f"Bad faces shape: {F.shape}, expected (M,3)")

    return g.TriangularMeshGeometry(V, F)



def _add_axes(vis_node, scale=0.1):
    """
    meshcat.geometry.Axes 在不同版本里可能不存在。
    用 LineSegments 画 3 条线：X red, Y green, Z blue（兼容性最好）
    """
    pts = np.array(
        [
            [0, 0, 0], [scale, 0, 0],   # X
            [0, 0, 0], [0, scale, 0],   # Y
            [0, 0, 0], [0, 0, scale],   # Z
        ],
        dtype=float,
    ).T  # 3x6

    cols = np.array(
        [
            [1, 0, 0], [1, 0, 0],       # X red
            [0, 1, 0], [0, 1, 0],       # Y green
            [0, 0, 1], [0, 0, 1],       # Z blue
        ],
        dtype=float,
    ).T  # 3x6

    vis_node.set_object(
        g.LineSegments(
            g.PointsGeometry(pts, color=cols),
            g.LineBasicMaterial(linewidth=2),
        )
    )


def build_scene(
    vis: meshcat.Visualizer,
    urdf_path: str,
    asset_root: str,
    spheres_yml: str,
    prefer_collision: bool,
    grid_cols: int,
    spacing: float,
):
    data = _load_yaml(spheres_yml)
    if "collision_spheres" not in data:
        raise ValueError(f"{spheres_yml} has no 'collision_spheres' key.")
    collision_spheres = data["collision_spheres"]

    tree = ET.parse(urdf_path)
    root = tree.getroot()
    link_map = {lk.get("name"): lk for lk in root.findall("link")}

    vis.delete()
    _add_axes(vis["/Axes"], scale=0.12)

    link_names = list(collision_spheres.keys())

    for idx, link_name in enumerate(link_names):
        link_elem = link_map.get(link_name)
        if link_elem is None:
            print(f"[WARN] Link not found in URDF: {link_name}")
            continue

        row = idx // grid_cols
        col = idx % grid_cols
        base_T = tf.translation_matrix([col * spacing, -row * spacing, 0.0])

        link_path = f"/Links/{link_name}"
        vis[link_path].set_transform(base_T)

        mesh = _load_link_geometry(link_elem, asset_root, prefer_collision=prefer_collision)
        if mesh is not None:
            mesh_geom = _mesh_to_meshcat_geom(mesh)
            vis[f"{link_path}/mesh"].set_object(
                mesh_geom,
                g.MeshLambertMaterial(color=0xB0B0B0, opacity=1.0),
            )
        else:
            # ✅ else 分支必须有可执行语句，否则会 IndentationError
            _add_axes(vis[f"{link_path}/axes"], scale=0.06)

        spheres_path = f"{link_path}/spheres"
        vis[spheres_path].delete()

        spheres = collision_spheres.get(link_name, [])
        for i, sp in enumerate(spheres):
            center = np.array(sp["center"], dtype=float)
            radius = float(sp["radius"])
            node = f"{spheres_path}/{i:03d}"
            vis[node].set_object(
                g.Sphere(radius),
                g.MeshLambertMaterial(color=0xFF4040, opacity=0.55),
            )
            T = tf.translation_matrix(center.tolist())
            vis[node].set_transform(T)

    print(f"[OK] Rendered {len(link_names)} links from {spheres_yml}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdf", required=True, help="Absolute path to the robot URDF")
    ap.add_argument("--asset_root", required=True, help="Absolute path to asset root for meshes")
    ap.add_argument("--spheres_yml", required=True, help="collision spheres yml to view/edit")
    ap.add_argument("--prefer_collision", action="store_true", help="Prefer collision geometry")
    ap.add_argument("--grid_cols", type=int, default=6)
    ap.add_argument("--spacing", type=float, default=0.25)
    ap.add_argument("--watch", action="store_true", help="Watch spheres_yml and live-reload")
    ap.add_argument("--poll", type=float, default=0.5)
    args = ap.parse_args()

    vis = meshcat.Visualizer()
    print(f"[MeshCat] Open this in your browser:\n  {vis.url()}\n", flush=True)

    def _render():
        build_scene(
            vis=vis,
            urdf_path=args.urdf,
            asset_root=args.asset_root,
            spheres_yml=args.spheres_yml,
            prefer_collision=args.prefer_collision,
            grid_cols=args.grid_cols,
            spacing=args.spacing,
        )

    _render()

    if not args.watch:
        print("[INFO] Not watching file. Re-run with --watch for live reload.")
        return

    last_mtime = os.path.getmtime(args.spheres_yml)
    print(f"[INFO] Watching {args.spheres_yml} ... (poll={args.poll}s)")
    while True:
        time.sleep(args.poll)
        try:
            mtime = os.path.getmtime(args.spheres_yml)
        except FileNotFoundError:
            continue
        if mtime != last_mtime:
            last_mtime = mtime
            try:
                _render()
            except Exception as e:
                print(f"[WARN] Reload failed: {e}")


if __name__ == "__main__":
    main()
