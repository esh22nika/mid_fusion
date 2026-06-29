"""
Geometric Inference Engine for MID-Fusion / Fusion++ style object-centric SLAM.

Implements research-grade geometric analysis on per-object reconstructed meshes:
  Stage 1: Per-object geometry (PCA-OBB, surface normals, curvature)
  Stage 2: Pose graph construction & SE(3) optimization
  Stage 3: Volumetric occlusion descriptor (VOD) via raycasting
  Stage 4: Geometric accessibility index (GAI) — shell-based free-space
  Stage 5: Support surface & contact graph
  Stage 6: Grasp affordance estimation for robotic manipulation
"""

import open3d as o3d
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import json
import os
from pathlib import Path

OUTPUT_DIR = "/data/midfusion_output"

GAI_SHELL_INNER = 0.02
GAI_SHELL_OUTER = 0.12
GAI_NUM_RAYS = 128
VOD_NUM_RAYS = 256

COCO_LABELS = {
    0: "background", 1: "person", 2: "bicycle", 3: "car", 4: "motorcycle",
    5: "airplane", 6: "bus", 7: "train", 8: "truck", 9: "boat",
    10: "traffic light", 11: "fire hydrant", 12: "stop sign", 13: "parking meter",
    14: "bench", 15: "bird", 16: "cat", 17: "dog", 18: "horse",
    19: "sheep", 20: "cow", 21: "elephant", 22: "bear", 23: "zebra",
    24: "giraffe", 25: "backpack", 26: "umbrella", 27: "handbag",
    28: "tie", 29: "suitcase", 30: "frisbee", 31: "skis",
    32: "snowboard", 33: "sports ball", 34: "kite", 35: "baseball bat",
    36: "baseball glove", 37: "skateboard", 38: "surfboard", 39: "tennis racket",
    40: "bottle", 41: "wine glass", 42: "cup", 43: "fork", 44: "knife",
    45: "spoon", 46: "bowl", 47: "banana", 48: "apple", 49: "sandwich",
    50: "orange", 51: "broccoli", 52: "carrot", 53: "hot dog", 54: "pizza",
    55: "donut", 56: "cake", 57: "chair", 58: "couch", 59: "potted plant",
    60: "bed", 61: "dining table", 62: "toilet", 63: "tv", 64: "laptop",
    65: "mouse", 66: "remote", 67: "keyboard", 68: "cell phone",
    69: "microwave", 70: "oven", 71: "toaster", 72: "sink",
    73: "refrigerator", 74: "book", 75: "clock", 76: "vase",
    77: "scissors", 78: "teddy bear", 79: "hair drier", 80: "toothbrush",
}


# ── SE(3) Lie algebra utilities ──────────────────────────────────────────

def skew(v):
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])


def se3_exp(xi):
    omega = xi[3:6]
    v = xi[0:3]
    theta = np.linalg.norm(omega)
    T = np.eye(4)
    if theta < 1e-10:
        T[0:3, 3] = v
        return T
    omega_hat = skew(omega)
    omega_hat2 = omega_hat @ omega_hat
    A = np.sin(theta) / theta
    B = (1 - np.cos(theta)) / (theta * theta)
    C = (1 - A) / (theta * theta)
    R = np.eye(3) + A * omega_hat + B * omega_hat2
    V = np.eye(3) + B * omega_hat + C * omega_hat2
    T[0:3, 0:3] = R
    T[0:3, 3] = V @ v
    return T


def se3_log(T):
    R = T[0:3, 0:3]
    t = T[0:3, 3]
    cos_theta = (np.trace(R) - 1) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = np.arccos(cos_theta)

    if theta < 1e-10:
        return np.concatenate([t, np.zeros(3)])

    ln_R = (theta / (2 * np.sin(theta))) * (R - R.T)
    omega = np.array([ln_R[2, 1], ln_R[0, 2], ln_R[1, 0]])

    omega_hat = skew(omega)
    omega_hat2 = omega_hat @ omega_hat
    A = np.sin(theta) / theta
    B = (1 - np.cos(theta)) / (theta * theta)
    V_inv = np.eye(3) - 0.5 * omega_hat + (1.0 / (theta * theta)) * (1 - A / (2 * B)) * omega_hat2
    v = V_inv @ t
    return np.concatenate([v, omega])


# ── Object loading ───────────────────────────────────────────────────────

def load_object(obj_id, out_dir):
    ply_path = f"{out_dir}/obj_{obj_id}.ply"
    meta_path = f"{out_dir}/obj_{obj_id}_meta.txt"
    if not os.path.exists(ply_path):
        return None

    mesh = o3d.io.read_triangle_mesh(ply_path)
    if len(mesh.vertices) == 0:
        pcd = o3d.io.read_point_cloud(ply_path)
        if len(pcd.points) == 0:
            return None
        pts = np.asarray(pcd.points)
    else:
        mesh.compute_vertex_normals()
        pts = np.asarray(mesh.vertices)

    meta = {"class_id": 0, "pose": np.eye(4)}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            lines = f.read().splitlines()
        if len(lines) >= 6:
            meta["class_id"] = int(lines[0].split()[1])
            pose = np.array([[float(x) for x in l.split()] for l in lines[2:6]])
            meta["pose"] = pose

    pcd_world = o3d.geometry.PointCloud()
    pcd_world.points = o3d.utility.Vector3dVector(pts)
    pcd_world.transform(meta["pose"])

    if len(mesh.vertices) > 0 and mesh.has_vertex_normals():
        normals = np.asarray(mesh.vertex_normals)
        R = meta["pose"][:3, :3]
        normals_world = (R @ normals.T).T
        pcd_world.normals = o3d.utility.Vector3dVector(normals_world)
    else:
        if len(pcd_world.points) >= 10:
            pcd_world.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.03, max_nn=30)
            )

    return pcd_world, mesh, meta


# ── Stage 1: Per-object geometry ─────────────────────────────────────────

def compute_pca_obb(pts):
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    cov = np.cov(centered.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    projected = centered @ eigenvectors
    obb_min = projected.min(axis=0)
    obb_max = projected.max(axis=0)
    obb_extent = obb_max - obb_min
    obb_center = centroid + eigenvectors @ ((obb_min + obb_max) / 2)
    obb_volume = float(np.prod(obb_extent))

    R_obb = eigenvectors
    if np.linalg.det(R_obb) < 0:
        R_obb[:, 2] *= -1

    return {
        "center": obb_center.tolist(),
        "extent": obb_extent.tolist(),
        "volume": round(obb_volume, 8),
        "axes": R_obb.tolist(),
        "eigenvalues": eigenvalues.tolist(),
    }


def compute_surface_normals_distribution(pcd):
    if not pcd.has_normals():
        return {"dominant_normal": [0, 1, 0], "normal_variance": 1.0, "planarity": 0.0}

    normals = np.asarray(pcd.normals)
    if len(normals) == 0:
        return {"dominant_normal": [0, 1, 0], "normal_variance": 1.0, "planarity": 0.0}

    cov = np.cov(normals.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    dominant_normal = eigenvectors[:, 0].tolist()
    total_var = eigenvalues.sum()
    planarity = float(1.0 - eigenvalues[2] / max(total_var, 1e-12))
    linearity = float((eigenvalues[0] - eigenvalues[1]) / max(eigenvalues[0], 1e-12))
    sphericity = float(eigenvalues[2] / max(eigenvalues[0], 1e-12))

    return {
        "dominant_normal": dominant_normal,
        "normal_variance": round(float(total_var), 6),
        "planarity": round(planarity, 4),
        "linearity": round(linearity, 4),
        "sphericity": round(sphericity, 4),
    }


def compute_curvature(pcd, k=30):
    if len(pcd.points) < k:
        return {"mean_curvature": 0.0, "gaussian_curvature": 0.0, "curvature_histogram": []}

    pts = np.asarray(pcd.points)
    tree = cKDTree(pts)

    curvatures = []
    n_samples = min(len(pts), 2000)
    indices = np.random.choice(len(pts), n_samples, replace=False)

    for idx in indices:
        _, nn_idx = tree.query(pts[idx], k=min(k, len(pts)))
        if len(nn_idx) < 4:
            continue
        neighbors = pts[nn_idx]
        centered = neighbors - neighbors.mean(axis=0)
        cov = np.cov(centered.T)
        eigvals = np.linalg.eigvalsh(cov)
        eigvals = np.sort(eigvals)
        curvature = eigvals[0] / max(eigvals.sum(), 1e-12)
        curvatures.append(curvature)

    if not curvatures:
        return {"mean_curvature": 0.0, "gaussian_curvature": 0.0, "curvature_histogram": []}

    curvatures = np.array(curvatures)
    hist, _ = np.histogram(curvatures, bins=10, range=(0, 0.5))
    hist_normalized = (hist / max(hist.sum(), 1)).tolist()

    return {
        "mean_curvature": round(float(curvatures.mean()), 6),
        "std_curvature": round(float(curvatures.std()), 6),
        "max_curvature": round(float(curvatures.max()), 6),
        "curvature_histogram": [round(v, 4) for v in hist_normalized],
    }


def classify_shape(obb, normals_dist, curvature):
    extent = np.array(obb["extent"])
    sorted_ext = np.sort(extent)[::-1]
    ratio_12 = sorted_ext[0] / max(sorted_ext[1], 1e-6)
    ratio_23 = sorted_ext[1] / max(sorted_ext[2], 1e-6)

    planarity = normals_dist["planarity"]
    mean_curv = curvature["mean_curvature"]

    if planarity > 0.85 and mean_curv < 0.05:
        shape = "planar"
    elif ratio_12 > 3.0 and ratio_23 < 1.5:
        shape = "elongated"
    elif max(ratio_12, ratio_23) < 1.5 and mean_curv > 0.15:
        shape = "spherical"
    elif max(ratio_12, ratio_23) < 1.5 and mean_curv < 0.05:
        shape = "cubic"
    elif ratio_12 < 1.5 and ratio_23 > 2.0:
        shape = "cylindrical"
    elif mean_curv > 0.1:
        shape = "convex"
    else:
        shape = "irregular"

    return shape


def compute_object_geometry(pcd, mesh):
    pts = np.asarray(pcd.points)
    if len(pts) == 0:
        return {}

    centroid = pts.mean(axis=0)

    aabb = pcd.get_axis_aligned_bounding_box()
    aabb_extent = aabb.get_extent()
    aabb_volume = float(np.prod(aabb_extent))

    pca_obb = compute_pca_obb(pts)
    normals_dist = compute_surface_normals_distribution(pcd)
    curvature = compute_curvature(pcd)
    shape = classify_shape(pca_obb, normals_dist, curvature)

    convex_hull_volume = 0.0
    try:
        if len(pts) >= 4:
            hull = ConvexHull(pts)
            convex_hull_volume = float(hull.volume)
    except Exception:
        pass

    mesh_surface_area = 0.0
    if len(mesh.triangles) > 0:
        mesh_surface_area = float(mesh.get_surface_area())

    return {
        "centroid_xyz": centroid.tolist(),
        "aabb_extent_xyz": aabb_extent.tolist(),
        "aabb_min": aabb.get_min_bound().tolist(),
        "aabb_max": aabb.get_max_bound().tolist(),
        "aabb_volume_m3": round(aabb_volume, 8),
        "obb": pca_obb,
        "convex_hull_volume_m3": round(convex_hull_volume, 8),
        "surface_area_m2": round(mesh_surface_area, 6),
        "point_count": len(pts),
        "normals": normals_dist,
        "curvature": curvature,
        "shape_class": shape,
    }


# ── Stage 2: Pose graph construction & optimization ──────────────────────

def build_pose_graph(objects_world, camera_poses=None):
    obj_ids = sorted(objects_world.keys())
    if len(obj_ids) < 2:
        return {"nodes": [], "edges": [], "optimized": False}

    nodes = []
    edges = []

    for oid in obj_ids:
        _, _, meta = objects_world[oid]
        pose = meta["pose"]
        nodes.append({
            "id": f"obj_{oid}",
            "type": "object",
            "pose": pose.tolist(),
            "position": pose[:3, 3].tolist(),
        })

    if camera_poses:
        for i, cp in enumerate(camera_poses):
            nodes.append({
                "id": f"cam_{i}",
                "type": "camera",
                "pose": cp.tolist(),
                "position": cp[:3, 3].tolist(),
            })

    for i, oid_a in enumerate(obj_ids):
        pcd_a, _, _ = objects_world[oid_a]
        pts_a = np.asarray(pcd_a.points)
        if len(pts_a) == 0:
            continue
        centroid_a = pts_a.mean(axis=0)

        for j, oid_b in enumerate(obj_ids):
            if j <= i:
                continue
            pcd_b, _, _ = objects_world[oid_b]
            pts_b = np.asarray(pcd_b.points)
            if len(pts_b) == 0:
                continue
            centroid_b = pts_b.mean(axis=0)

            distance = float(np.linalg.norm(centroid_a - centroid_b))

            tree_b = cKDTree(pts_b)
            dists, _ = tree_b.query(pts_a[np.random.choice(len(pts_a), min(500, len(pts_a)), replace=False)], k=1)
            min_dist = float(dists.min())
            mean_dist = float(dists.mean())

            T_ab = np.linalg.inv(objects_world[oid_a][2]["pose"]) @ objects_world[oid_b][2]["pose"]

            info_weight = 1.0 / max(distance, 0.01)
            if min_dist < 0.02:
                edge_type = "contact"
                info_weight *= 10.0
            elif min_dist < 0.05:
                edge_type = "proximity"
                info_weight *= 5.0
            else:
                edge_type = "spatial"

            edges.append({
                "from": f"obj_{oid_a}",
                "to": f"obj_{oid_b}",
                "type": edge_type,
                "distance": round(distance, 4),
                "min_distance": round(min_dist, 4),
                "mean_distance": round(mean_dist, 4),
                "relative_pose": T_ab.tolist(),
                "information_weight": round(info_weight, 4),
            })

    optimized_poses = optimize_pose_graph(nodes, edges, objects_world)

    return {
        "nodes": nodes,
        "edges": edges,
        "optimized": optimized_poses is not None,
        "optimized_poses": optimized_poses,
    }


def optimize_pose_graph(nodes, edges, objects_world):
    obj_nodes = [n for n in nodes if n["type"] == "object"]
    if len(obj_nodes) < 2 or len(edges) == 0:
        return None

    node_index = {n["id"]: i for i, n in enumerate(obj_nodes)}
    n_nodes = len(obj_nodes)
    x0 = np.zeros(n_nodes * 6)

    for i, n in enumerate(obj_nodes):
        pose = np.array(n["pose"])
        xi = se3_log(pose)
        x0[i * 6:(i + 1) * 6] = xi

    def residual_fn(x):
        residuals = []
        for edge in edges:
            if edge["from"] not in node_index or edge["to"] not in node_index:
                continue
            i = node_index[edge["from"]]
            j = node_index[edge["to"]]
            T_i = se3_exp(x[i * 6:(i + 1) * 6])
            T_j = se3_exp(x[j * 6:(j + 1) * 6])
            T_ij_measured = np.array(edge["relative_pose"])
            T_ij_estimated = np.linalg.inv(T_i) @ T_j

            err = se3_log(np.linalg.inv(T_ij_measured) @ T_ij_estimated)
            w = np.sqrt(edge["information_weight"])
            residuals.extend((err * w).tolist())

        if not residuals:
            return np.zeros(1)
        return np.array(residuals)

    try:
        result = least_squares(residual_fn, x0, method='lm', max_nfev=200)
        optimized = {}
        for i, n in enumerate(obj_nodes):
            T_opt = se3_exp(result.x[i * 6:(i + 1) * 6])
            optimized[n["id"]] = {
                "pose": T_opt.tolist(),
                "position": T_opt[:3, 3].tolist(),
            }
        return optimized
    except Exception as e:
        print(f"Pose graph optimization failed: {e}")
        return None


# ── Stage 3: Volumetric Occlusion Descriptor (VOD) ───────────────────────

def compute_vod(target_id, objects_world, camera_origin=np.zeros(3)):
    target_pcd, _, _ = objects_world[target_id]
    target_pts = np.asarray(target_pcd.points)
    if len(target_pts) == 0:
        return {
            "occluded_by": [], "occlusion_type": "none",
            "observed_volume_ratio": 0.0, "ray_length_m": 0.0,
            "visibility_from_directions": {},
        }

    centroid = target_pts.mean(axis=0)
    ray_dir = centroid - camera_origin
    ray_len = np.linalg.norm(ray_dir)
    if ray_len < 1e-6:
        ray_dir = np.array([0, 0, 1])
        ray_len = 1.0
    ray_dir_norm = ray_dir / ray_len

    all_other_pts = []
    other_ids = []
    for oid, (opcd, _, _) in objects_world.items():
        if oid == target_id:
            continue
        other_pts = np.asarray(opcd.points)
        if len(other_pts) > 0:
            all_other_pts.append(other_pts)
            other_ids.append((oid, len(other_pts)))

    occluded_by = []
    occlusion_type = "none"
    occlusion_ratio = 0.0

    if all_other_pts:
        combined = np.vstack(all_other_pts)
        vecs = combined - camera_origin
        t_vals = vecs @ ray_dir_norm
        mask = (t_vals > 0) & (t_vals < ray_len * 0.95)
        if mask.any():
            proj = np.outer(t_vals[mask], ray_dir_norm)
            perp = vecs[mask] - proj
            perp_dist = np.linalg.norm(perp, axis=1)

            target_extent = target_pcd.get_axis_aligned_bounding_box().get_extent()
            threshold = float(np.linalg.norm(target_extent)) * 0.25

            blocking = perp_dist < threshold
            if blocking.any():
                offset = 0
                for oid, npts in other_ids:
                    start = offset
                    end = offset + npts
                    in_mask = mask[start:end]
                    if in_mask.any():
                        proj_sub = np.outer(t_vals[start:end][in_mask], ray_dir_norm)
                        perp_sub = vecs[start:end][in_mask] - proj_sub
                        if (np.linalg.norm(perp_sub, axis=1) < threshold).any():
                            occluded_by.append(oid)
                    offset = end

                if occluded_by:
                    occlusion_type = "partial" if len(occluded_by) == 1 else "compound"

    directions = {
        "top": np.array([0, 1, 0]),
        "bottom": np.array([0, -1, 0]),
        "front": np.array([0, 0, -1]),
        "back": np.array([0, 0, 1]),
        "left": np.array([-1, 0, 0]),
        "right": np.array([1, 0, 0]),
    }
    visibility = {}
    if all_other_pts:
        combined_tree = cKDTree(np.vstack(all_other_pts))
        for dname, dvec in directions.items():
            n_visible = 0
            n_total = min(len(target_pts), 500)
            sample_idx = np.random.choice(len(target_pts), n_total, replace=False)
            for idx in sample_idx:
                pt = target_pts[idx]
                ray_sample = pt + dvec * 0.1
                d, _ = combined_tree.query(ray_sample, k=1)
                if d > 0.02:
                    n_visible += 1
            visibility[dname] = round(n_visible / n_total, 3)
    else:
        visibility = {d: 1.0 for d in directions}

    cam_to_pts = target_pts - camera_origin
    depths = cam_to_pts @ ray_dir_norm
    median_depth = np.median(depths)
    front_pts = (depths < median_depth).sum()
    obs_ratio = round(float(front_pts) / max(len(target_pts), 1), 3)

    return {
        "occluded_by": occluded_by,
        "occlusion_type": occlusion_type,
        "observed_volume_ratio": obs_ratio,
        "ray_length_m": round(float(ray_len), 4),
        "visibility_from_directions": visibility,
    }


# ── Stage 4: Geometric Accessibility Index (GAI) ────────────────────────

def compute_gai(target_id, objects_world):
    target_pcd, _, _ = objects_world[target_id]
    target_pts = np.asarray(target_pcd.points)
    if len(target_pts) == 0:
        return {"directional_accessibility": {}, "overall_accessibility": 0.0}

    centroid = target_pts.mean(axis=0)

    other_pts_list = []
    for oid, (opcd, _, _) in objects_world.items():
        if oid == target_id:
            continue
        op = np.asarray(opcd.points)
        if len(op) > 0:
            other_pts_list.append(op)

    kdtree = None
    if other_pts_list:
        all_other = np.vstack(other_pts_list)
        if len(all_other) > 0:
            pcd_other = o3d.geometry.PointCloud()
            pcd_other.points = o3d.utility.Vector3dVector(all_other)
            kdtree = o3d.geometry.KDTreeFlann(pcd_other)

    ray_directions = {
        "top": np.array([0, 1, 0]),
        "bottom": np.array([0, -1, 0]),
        "front": np.array([0, 0, -1]),
        "back": np.array([0, 0, 1]),
        "left": np.array([-1, 0, 0]),
        "right": np.array([1, 0, 0]),
        "top_front": np.array([0, 0.707, -0.707]),
        "top_back": np.array([0, 0.707, 0.707]),
        "top_left": np.array([-0.707, 0.707, 0]),
        "top_right": np.array([0.707, 0.707, 0]),
    }

    gai = {}
    for dir_name, dir_vec in ray_directions.items():
        dir_vec = dir_vec / np.linalg.norm(dir_vec)
        perp1 = np.cross(dir_vec, [0.0, 1.0, 0.001])
        if np.linalg.norm(perp1) < 0.01:
            perp1 = np.cross(dir_vec, [1.0, 0.0, 0.0])
        perp1 /= np.linalg.norm(perp1)
        perp2 = np.cross(dir_vec, perp1)

        free_rays = 0
        total = GAI_NUM_RAYS
        for i in range(total):
            angle = (i / total) * 2 * np.pi
            spread = 0.2
            ray = dir_vec + spread * (np.cos(angle) * perp1 + np.sin(angle) * perp2)
            ray /= np.linalg.norm(ray)

            blocked = False
            if kdtree is not None:
                for r in np.linspace(GAI_SHELL_INNER, GAI_SHELL_OUTER, 8):
                    sample_pt = centroid + r * ray
                    [k, _, _] = kdtree.search_radius_vector_3d(sample_pt, 0.02)
                    if k > 0:
                        blocked = True
                        break
            if not blocked:
                free_rays += 1

        gai[dir_name] = round(free_rays / total, 3)

    overall = np.mean(list(gai.values()))
    return {
        "directional_accessibility": gai,
        "overall_accessibility": round(float(overall), 3),
    }


# ── Stage 5: Support surface & contact graph ────────────────────────────

def compute_support_relationships(objects_world):
    obj_ids = sorted(objects_world.keys())
    support_graph = {}

    for oid in obj_ids:
        pcd, _, meta = objects_world[oid]
        pts = np.asarray(pcd.points)
        if len(pts) == 0:
            continue

        y_min = pts[:, 1].min()
        y_max = pts[:, 1].max()
        centroid = pts.mean(axis=0)
        bottom_pts = pts[pts[:, 1] < y_min + 0.02 * (y_max - y_min + 1e-6)]

        supported_by = []
        supports = []

        for other_id in obj_ids:
            if other_id == oid:
                continue
            other_pcd, _, _ = objects_world[other_id]
            other_pts = np.asarray(other_pcd.points)
            if len(other_pts) == 0:
                continue

            other_y_max = other_pts[:, 1].max()
            other_y_min = other_pts[:, 1].min()
            other_centroid = other_pts.mean(axis=0)

            if len(bottom_pts) > 0:
                tree = cKDTree(other_pts)
                dists, _ = tree.query(bottom_pts[:min(100, len(bottom_pts))], k=1)
                contact_ratio = (dists < 0.03).sum() / len(dists)

                if contact_ratio > 0.1 and other_centroid[1] < centroid[1]:
                    supported_by.append(other_id)

            top_pts = pts[pts[:, 1] > y_max - 0.02 * (y_max - y_min + 1e-6)]
            if len(top_pts) > 0:
                tree2 = cKDTree(other_pts)
                dists2, _ = tree2.query(top_pts[:min(100, len(top_pts))], k=1)
                contact_ratio2 = (dists2 < 0.03).sum() / len(dists2)
                if contact_ratio2 > 0.1 and other_centroid[1] > centroid[1]:
                    supports.append(other_id)

        support_graph[oid] = {
            "supported_by": supported_by,
            "supports": supports,
            "height_above_ground": round(float(y_min), 4),
            "is_grounded": y_min < 0.02,
        }

    return support_graph


# ── Stage 6: Grasp affordance for robotic manipulation ───────────────────

def compute_grasp_affordances(pcd, obb, shape_class):
    pts = np.asarray(pcd.points)
    if len(pts) == 0:
        return {}

    extent = np.array(obb["extent"])
    axes = np.array(obb["axes"])
    center = np.array(obb["center"])

    sorted_dim_idx = np.argsort(extent)
    min_dim = extent[sorted_dim_idx[0]]
    mid_dim = extent[sorted_dim_idx[1]]
    max_dim = extent[sorted_dim_idx[2]]

    approach_dirs = []

    grip_axis = axes[:, sorted_dim_idx[0]]
    approach_axis = axes[:, sorted_dim_idx[2]]
    approach_dirs.append({
        "direction": approach_axis.tolist(),
        "grip_axis": grip_axis.tolist(),
        "grip_width": round(float(min_dim), 4),
        "type": "parallel_jaw",
        "confidence": 0.0,
    })

    grip_axis2 = axes[:, sorted_dim_idx[1]]
    approach_axis2 = axes[:, sorted_dim_idx[0]]
    approach_dirs.append({
        "direction": approach_axis2.tolist(),
        "grip_axis": grip_axis2.tolist(),
        "grip_width": round(float(mid_dim), 4),
        "type": "parallel_jaw",
        "confidence": 0.0,
    })

    max_gripper_width = 0.10
    for g in approach_dirs:
        w = g["grip_width"]
        if w < max_gripper_width:
            g["confidence"] = round(max(0, 1.0 - (w / max_gripper_width) ** 2), 3)
        else:
            g["confidence"] = 0.0

    top_approach = {
        "direction": [0.0, -1.0, 0.0],
        "grip_axis": axes[:, sorted_dim_idx[0]].tolist(),
        "grip_width": round(float(min_dim), 4),
        "type": "top_down",
        "confidence": round(min(1.0, 0.8 if min_dim < max_gripper_width else 0.1), 3),
    }
    approach_dirs.append(top_approach)

    best = max(approach_dirs, key=lambda x: x["confidence"])

    return {
        "graspable": best["confidence"] > 0.3,
        "best_grasp": best,
        "all_grasps": approach_dirs,
        "min_grip_dimension_m": round(float(min_dim), 4),
        "max_dimension_m": round(float(max_dim), 4),
    }


# ── Main pipeline ────────────────────────────────────────────────────────

def build_geometric_world_model(out_dir):
    obj_ids = sorted([
        int(p.stem.split("_")[1])
        for p in Path(out_dir).glob("obj_*.ply")
    ])
    print(f"Found {len(obj_ids)} object PLY files: {obj_ids}")

    objects_world = {}
    for oid in obj_ids:
        result = load_object(oid, out_dir)
        if result:
            objects_world[oid] = result
            pts = np.asarray(result[0].points)
            print(f"  obj_{oid}: {len(pts)} points, class={result[2]['class_id']}")
        else:
            print(f"  obj_{oid}: EMPTY (no vertices)")

    if not objects_world:
        print("No objects with geometry found. Writing empty model.")
        out_path = f"{out_dir}/geometric_world_model.json"
        with open(out_path, "w") as f:
            json.dump({}, f, indent=2)
        return {}

    print("\n[Stage 2] Building pose graph...")
    pose_graph = build_pose_graph(objects_world)
    print(f"  {len(pose_graph['nodes'])} nodes, {len(pose_graph['edges'])} edges")

    print("[Stage 5] Computing support relationships...")
    support_graph = compute_support_relationships(objects_world)

    world_model = {}
    for oid in obj_ids:
        if oid not in objects_world:
            meta_path = f"{out_dir}/obj_{oid}_meta.txt"
            class_id = 0
            pose = np.eye(4)
            if os.path.exists(meta_path):
                with open(meta_path) as f:
                    lines = f.read().splitlines()
                if len(lines) >= 6:
                    class_id = int(lines[0].split()[1])
                    pose = [[float(x) for x in l.split()] for l in lines[2:6]]

            world_model[f"obj_{oid}"] = {
                "class_id": class_id,
                "label": COCO_LABELS.get(class_id, f"unknown_{class_id}"),
                "pose": pose if isinstance(pose, list) else pose.tolist(),
                "geometry": {},
                "occlusion": {
                    "occluded_by": [], "occlusion_type": "none",
                    "observed_volume_ratio": 0.0, "ray_length_m": 0.0,
                    "visibility_from_directions": {},
                },
                "accessibility": {
                    "directional_accessibility": {}, "overall_accessibility": 0.0,
                },
                "support": {},
                "grasp_affordance": {},
            }
            continue

        pcd, mesh, meta = objects_world[oid]
        print(f"\n[Object {oid}] Processing...")

        print(f"  [Stage 1] Geometry & shape analysis...")
        geom = compute_object_geometry(pcd, mesh)

        print(f"  [Stage 3] VOD...")
        vod = compute_vod(oid, objects_world)

        print(f"  [Stage 4] GAI...")
        gai = compute_gai(oid, objects_world)

        print(f"  [Stage 6] Grasp affordance...")
        grasp = {}
        if geom and "obb" in geom:
            grasp = compute_grasp_affordances(pcd, geom["obb"], geom.get("shape_class", "unknown"))

        support = support_graph.get(oid, {})

        world_model[f"obj_{oid}"] = {
            "class_id": meta["class_id"],
            "label": COCO_LABELS.get(meta["class_id"], f"unknown_{meta['class_id']}"),
            "pose": meta["pose"].tolist(),
            "geometry": geom,
            "occlusion": vod,
            "accessibility": gai,
            "support": support,
            "grasp_affordance": grasp,
        }
        print(f"  -> shape={geom.get('shape_class','?')}, "
              f"pts={geom.get('point_count',0)}, "
              f"graspable={grasp.get('graspable', False)}")

    world_model["_pose_graph"] = {
        "nodes": pose_graph["nodes"],
        "edges": pose_graph["edges"],
        "optimized": pose_graph["optimized"],
    }

    scene_objects = {k: v for k, v in world_model.items() if not k.startswith("_")}
    n_with_geometry = sum(1 for v in scene_objects.values() if v.get("geometry"))
    n_graspable = sum(1 for v in scene_objects.values()
                      if v.get("grasp_affordance", {}).get("graspable", False))

    world_model["_scene_summary"] = {
        "total_objects": len(scene_objects),
        "objects_with_geometry": n_with_geometry,
        "graspable_objects": n_graspable,
        "pose_graph_edges": len(pose_graph["edges"]),
    }

    out_path = f"{out_dir}/geometric_world_model.json"
    with open(out_path, "w") as f:
        json.dump(world_model, f, indent=2, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))

    print(f"\nWorld model written to {out_path}")
    print(f"  {len(scene_objects)} objects, {n_with_geometry} with geometry, "
          f"{n_graspable} graspable")
    return world_model


if __name__ == "__main__":
    build_geometric_world_model(OUTPUT_DIR)
