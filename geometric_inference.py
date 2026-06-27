import open3d as o3d
import numpy as np
import json
import os
from pathlib import Path

# ── CONFIG ──────────────────────────────────────────────────────────────
OUTPUT_DIR = "/data/midfusion_output"
RAYCAST_DIRS = ["top", "front", "back", "left", "right"]
RAY_DIRECTIONS = {
    "top":   np.array([0,  1,  0]),
    "front": np.array([0,  0, -1]),
    "back":  np.array([0,  0,  1]),
    "left":  np.array([-1, 0,  0]),
    "right": np.array([1,  0,  0]),
}
GAI_SHELL_INNER = 0.05   # 5cm from surface
GAI_SHELL_OUTER = 0.15   # 15cm from surface
GAI_NUM_RAYS    = 64     # rays per direction


# ── LOAD OBJECTS ─────────────────────────────────────────────────────────
def load_object(obj_id, out_dir):
    ply_path  = f"{out_dir}/obj_{obj_id}.ply"
    meta_path = f"{out_dir}/obj_{obj_id}_meta.txt"
    if not os.path.exists(ply_path):
        return None
    pcd = o3d.io.read_point_cloud(ply_path)
    meta = {}
    with open(meta_path) as f:
        lines = f.read().splitlines()
    meta["class_id"] = int(lines[0].split()[1])
    # Parse 4x4 pose matrix from lines[2:6]
    pose = np.array([[float(x) for x in l.split()] for l in lines[2:6]])
    # Transform point cloud to world coordinates
    pcd.transform(pose)
    meta["pose"] = pose
    return pcd, meta


# ── OBJECT GEOMETRY (Stage 4A) ────────────────────────────────────────────
def compute_object_geometry(pcd):
    pts = np.asarray(pcd.points)
    if len(pts) == 0:
        return {}
    centroid  = pts.mean(axis=0)
    bbox      = pcd.get_axis_aligned_bounding_box()
    extent    = bbox.get_extent()             # [dx, dy, dz]
    volume    = float(extent[0] * extent[1] * extent[2])   # bounding box volume
    # Oriented bounding box for better volume estimate
    try:
        obb   = pcd.get_oriented_bounding_box()
        obb_vol = float(np.prod(obb.extent))
    except:
        obb_vol = volume

    return {
        "centroid_xyz":       centroid.tolist(),
        "bbox_extent_xyz":    extent.tolist(),
        "bbox_volume_m3":     round(volume, 6),
        "obb_volume_m3":      round(obb_vol, 6),
        "point_count":        len(pts),
    }


# ── VOLUMETRIC OCCLUSION DESCRIPTOR — VOD (Stage 4B) ─────────────────────
# 3D raycasting from camera origin through each object centroid.
# Checks if any other object's point cloud intersects that ray.
def compute_vod(target_id, objects_world, camera_origin=np.zeros(3)):
    """
    objects_world: dict of {obj_id: (pcd, meta)}
    Returns occlusion info for target object.
    """
    target_pcd, target_meta = objects_world[target_id]
    target_pts  = np.asarray(target_pcd.points)
    centroid    = target_pts.mean(axis=0)

    # Ray from camera to target centroid
    ray_dir = centroid - camera_origin
    ray_len = np.linalg.norm(ray_dir)
    ray_dir_norm = ray_dir / ray_len

    occluded_by = []
    occlusion_type = "none"

    for other_id, (other_pcd, _) in objects_world.items():
        if other_id == target_id:
            continue
        other_pts = np.asarray(other_pcd.points)
        if len(other_pts) == 0:
            continue

        # Project other object's points onto the ray
        # Point P is near ray if ||(P - origin) - ((P-origin)·dir)*dir|| < threshold
        vecs     = other_pts - camera_origin          # (N, 3)
        t_vals   = vecs @ ray_dir_norm                # projection along ray
        # Only consider points between camera and target
        mask     = (t_vals > 0) & (t_vals < ray_len)
        if not mask.any():
            continue
        proj     = np.outer(t_vals[mask], ray_dir_norm)  # (M, 3)
        perp     = vecs[mask] - proj
        dist     = np.linalg.norm(perp, axis=1)

        # Object bounding sphere radius as threshold
        other_extent = other_pcd.get_axis_aligned_bounding_box().get_extent()
        threshold = np.linalg.norm(other_extent) * 0.3   # 30% of diagonal

        if (dist < threshold).any():
            occluded_by.append(other_id)
            occlusion_type = "frontal"

    # Observed volume ratio = visible points / total expected (approximation)
    # Use visibility from camera: points with z < centroid z are "visible side"
    cam_to_pts = target_pts - camera_origin
    depths     = cam_to_pts @ ray_dir_norm
    visible    = (depths < ray_len).sum()
    obs_ratio  = round(float(visible) / max(len(target_pts), 1), 3)

    return {
        "occluded_by":        occluded_by,
        "occlusion_type":     occlusion_type,
        "observed_volume_ratio": obs_ratio,
        "ray_length_m":       round(float(ray_len), 4),
    }


# ── GEOMETRIC ACCESSIBILITY INDEX — GAI (Stage 4C) ────────────────────────
# Shell-based free-space quantification.
# For each direction, cast rays from the object centroid outward
# into a shell [inner_r, outer_r]. Count rays that hit no other object.
def compute_gai(target_id, objects_world):
    target_pcd, _ = objects_world[target_id]
    target_pts    = np.asarray(target_pcd.points)
    centroid      = target_pts.mean(axis=0)

    # Build a combined point cloud of ALL other objects for intersection test
    other_pts_list = []
    for oid, (opcd, _) in objects_world.items():
        if oid == target_id:
            continue
        other_pts_list.append(np.asarray(opcd.points))
    kdtree = None
    if other_pts_list:
        all_other = np.vstack(other_pts_list)
        pcd_all_other = o3d.geometry.PointCloud()
        pcd_all_other.points = o3d.utility.Vector3dVector(all_other)
        kdtree = o3d.geometry.KDTreeFlann(pcd_all_other)

    gai = {}
    for dir_name, dir_vec in RAY_DIRECTIONS.items():
        # Build a fan of GAI_NUM_RAYS rays in a cone around the main direction
        # For simplicity: use the single main direction + small angular spread
        hits = 0
        total = GAI_NUM_RAYS

        # Perturb rays slightly around the main direction
        perp1 = np.cross(dir_vec, [0.0, 1.0, 0.0])
        if np.linalg.norm(perp1) < 0.01:
            perp1 = np.cross(dir_vec, [1.0, 0.0, 0.0])
        perp1 = perp1 / np.linalg.norm(perp1)
        perp2  = np.cross(dir_vec, perp1)

        for i in range(total):
            angle  = (i / total) * 2 * np.pi
            spread = 0.15   # radians, ~8.6 degrees cone
            ray    = dir_vec + spread * (np.cos(angle)*perp1 + np.sin(angle)*perp2)
            ray   /= np.linalg.norm(ray)

            # Shell: sample points along ray between inner and outer radius
            blocked = False
            if kdtree is not None:
                for r in np.linspace(GAI_SHELL_INNER, GAI_SHELL_OUTER, 6):
                    sample_pt = centroid + r * ray
                    # Check if any other object point is within voxel proximity
                    [k, idx, _] = kdtree.search_radius_vector_3d(sample_pt, 0.03)
                    if k > 0:   # 3cm proximity threshold
                        blocked = True
                        break
            if not blocked:
                hits += 1

        gai[dir_name] = round(hits / total, 3)

    return {"directional_accessibility": gai}


# ── MAIN ──────────────────────────────────────────────────────────────────
def build_geometric_world_model(out_dir):
    # Discover all objects
    obj_ids = sorted([
        int(p.stem.split("_")[1])
        for p in Path(out_dir).glob("obj_*.ply")
    ])

    objects_world = {}
    for oid in obj_ids:
        result = load_object(oid, out_dir)
        if result:
            objects_world[oid] = result

    world_model = {}
    for oid in obj_ids:
        pcd, meta = objects_world[oid]
        geom  = compute_object_geometry(pcd)
        vod   = compute_vod(oid, objects_world)
        gai   = compute_gai(oid, objects_world)

        world_model[f"obj_{oid}"] = {
            "class_id":    meta["class_id"],
            "geometry":    geom,
            "occlusion":   vod,
            "accessibility": gai,
        }

    # Write output
    out_path = f"{out_dir}/geometric_world_model.json"
    with open(out_path, "w") as f:
        json.dump(world_model, f, indent=2)

    print(f"World model written to {out_path}")
    print(json.dumps(world_model, indent=2))
    return world_model


if __name__ == "__main__":
    build_geometric_world_model(OUTPUT_DIR)
