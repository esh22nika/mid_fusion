"""
Fusion++-style per-object TSDF reconstruction from RGB-D + Mask R-CNN.

Uses RGBD odometry with keyframe-based drift correction for camera tracking,
per-object ScalableTSDFVolume for segmented reconstruction, and marching cubes
mesh extraction with float32 PLY export.
"""

import numpy as np
import cv2
import open3d as o3d
from pathlib import Path
import json
import sys
import time

# ── Camera intrinsics ────────────────────────────────────────────────────
FX, FY = 481.20, 480.00
CX, CY = 319.50, 239.50
WIDTH, HEIGHT = 640, 480
DEPTH_SCALE = 1000.0
DEPTH_MAX_INTEGRATE = 8.0
DEPTH_MAX_TRACK = 5.0
DEPTH_MIN = 0.1

# ── TSDF ─────────────────────────────────────────────────────────────────
VOXEL_SIZE = 0.006
SDF_TRUNC = 0.048
BG_VOXEL = 0.012
BG_TRUNC = 0.05

# ── Pipeline ─────────────────────────────────────────────────────────────
FRAME_SKIP = 1
MASK_MIN_PIXELS = 800
IOU_THRESHOLD = 0.2
MIN_OBS = 10
KEYFRAME_INTERVAL = 20

# Camera Y-down/Z-forward -> display Y-up
FLIP_YZ = np.diag([1.0, -1.0, -1.0, 1.0])


def get_intrinsic():
    intr = o3d.camera.PinholeCameraIntrinsic()
    intr.set_intrinsics(WIDTH, HEIGHT, FX, FY, CX, CY)
    return intr


def get_K():
    return np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]])


def load_frame(base_dir, idx):
    dp = base_dir / "depth" / f"{idx:05d}.png"
    rp = base_dir / "rgb" / f"{idx:05d}.png"
    if not dp.exists() or not rp.exists():
        return None, None
    depth = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED).astype(np.float32)
    rgb = cv2.cvtColor(cv2.imread(str(rp)), cv2.COLOR_BGR2RGB)
    return depth, rgb


def load_masks(base_dir, idx):
    md = base_dir / "mask_RCNN"
    mp = md / "mask" / f"{idx:04d}.npy"
    cp = md / "class_id" / f"{idx:04d}.npy"
    if not mp.exists():
        return None, None
    return np.load(str(mp)), np.load(str(cp))


def make_rgbd(depth, rgb, depth_trunc):
    d = o3d.geometry.Image(depth.astype(np.float32))
    c = o3d.geometry.Image(rgb.astype(np.uint8))
    return o3d.geometry.RGBDImage.create_from_color_and_depth(
        c, d, depth_scale=DEPTH_SCALE, depth_trunc=depth_trunc,
        convert_rgb_to_intensity=False,
    )


def make_rgbd_u16(depth, rgb):
    d = o3d.geometry.Image(depth.astype(np.uint16))
    c = o3d.geometry.Image(rgb.astype(np.uint8))
    return o3d.geometry.RGBDImage.create_from_color_and_depth(
        c, d, depth_scale=DEPTH_SCALE, depth_trunc=DEPTH_MAX_INTEGRATE,
        convert_rgb_to_intensity=False,
    )


def depth_to_pcd(depth, rgb, K, max_depth=DEPTH_MAX_TRACK):
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    valid = (depth > DEPTH_MIN * DEPTH_SCALE) & (depth < max_depth * DEPTH_SCALE)
    z = depth[valid] / DEPTH_SCALE
    x = (u[valid] - K[0, 2]) * z / K[0, 0]
    y = (v[valid] - K[1, 2]) * z / K[1, 1]
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.stack([x, y, z], axis=1))
    pcd.colors = o3d.utility.Vector3dVector(rgb[valid].astype(np.float64) / 255.0)
    return pcd


def mask_iou(m1, m2):
    return np.logical_and(m1, m2).sum() / max(np.logical_or(m1, m2).sum(), 1)


def mask_centroid(mask):
    ys, xs = np.where(mask > 0)
    return np.array([xs.mean(), ys.mean()]) if len(xs) > 0 else np.array([WIDTH / 2, HEIGHT / 2])


def write_ply_float32(path, mesh):
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    norms = np.asarray(mesh.vertex_normals, dtype=np.float32) if mesh.has_vertex_normals() else None
    colors = (np.asarray(mesh.vertex_colors) * 255).astype(np.uint8) if mesh.has_vertex_colors() else None
    tris = np.asarray(mesh.triangles, dtype=np.int32)
    with open(path, 'wb') as f:
        hdr = 'ply\nformat binary_little_endian 1.0\n'
        hdr += f'element vertex {len(verts)}\n'
        hdr += 'property float x\nproperty float y\nproperty float z\n'
        if norms is not None:
            hdr += 'property float nx\nproperty float ny\nproperty float nz\n'
        if colors is not None:
            hdr += 'property uchar red\nproperty uchar green\nproperty uchar blue\n'
        hdr += f'element face {len(tris)}\n'
        hdr += 'property list uchar int vertex_indices\n'
        hdr += 'end_header\n'
        f.write(hdr.encode())
        for i in range(len(verts)):
            f.write(verts[i].tobytes())
            if norms is not None: f.write(norms[i].tobytes())
            if colors is not None: f.write(colors[i].tobytes())
        for tri in tris:
            f.write(np.uint8(3).tobytes() + tri.tobytes())


class ObjectVolume:
    def __init__(self, obj_id, class_id):
        self.obj_id = obj_id
        self.class_id = class_id
        self.volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=VOXEL_SIZE, sdf_trunc=SDF_TRUNC,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )
        self.obs_count = 0
        self.last_seen = -1
        self.mask_history = []
        self.centroid_history = []

    def integrate(self, depth, rgb, T_wc, intrinsic):
        rgbd = make_rgbd_u16(depth, rgb)
        self.volume.integrate(rgbd, intrinsic, np.linalg.inv(T_wc))
        self.obs_count += 1

    def extract_mesh(self):
        try:
            m = self.volume.extract_triangle_mesh()
            m.compute_vertex_normals()
            return m
        except Exception:
            return o3d.geometry.TriangleMesh()


class FusionPipeline:
    def __init__(self, base_dir, output_dir):
        self.base_dir = Path(base_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.intrinsic = get_intrinsic()
        self.K = get_K()

        self.bg_volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=BG_VOXEL, sdf_trunc=BG_TRUNC,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )

        self.objects = {}
        self.next_id = 1
        self.T_wc = np.eye(4)
        self.frame_count = 0
        self.camera_poses = []

        # Keyframe tracking state
        self.keyframe_rgbd = None
        self.T_wc_at_keyframe = np.eye(4)
        self.T_kf_to_current = np.eye(4)
        self.frames_since_kf = 0

        # Model point cloud for drift correction
        self.model_pcd = None
        self.model_update_counter = 0

    def _find_n_frames(self):
        nd = len(list((self.base_dir / "depth").glob("*.png")))
        nm = len(list((self.base_dir / "mask_RCNN" / "mask").glob("*.npy")))
        return min(nd, nm)

    def _track_camera(self, depth, rgb):
        # Use tighter depth range for tracking (less noise from far objects)
        rgbd_track = make_rgbd(depth, rgb, DEPTH_MAX_TRACK)

        odo_option = o3d.pipelines.odometry.OdometryOption()
        odo_option.depth_diff_max = 0.1
        odo_option.depth_min = DEPTH_MIN
        odo_option.depth_max = DEPTH_MAX_TRACK

        if self.keyframe_rgbd is None:
            self.keyframe_rgbd = rgbd_track
            self.T_wc_at_keyframe = np.eye(4)
            self.T_kf_to_current = np.eye(4)
            self.T_wc = np.eye(4)
            # Initialize model point cloud
            self.model_pcd = depth_to_pcd(depth, rgb, self.K)
            self.model_pcd = self.model_pcd.voxel_down_sample(0.02)
            return

        # Track against keyframe (reduces accumulation of per-frame errors)
        success, T_kf_curr, info = o3d.pipelines.odometry.compute_rgbd_odometry(
            rgbd_track, self.keyframe_rgbd, self.intrinsic,
            self.T_kf_to_current,
            o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm(),
            odo_option,
        )

        if success:
            self.T_kf_to_current = T_kf_curr
            self.T_wc = self.T_wc_at_keyframe @ T_kf_curr

        self.frames_since_kf += 1

        # Update keyframe periodically
        if self.frames_since_kf >= KEYFRAME_INTERVAL:
            # Verify against model point cloud before accepting
            current_pcd = depth_to_pcd(depth, rgb, self.K)
            current_pcd = current_pcd.voxel_down_sample(0.02)

            if self.model_pcd is not None and len(current_pcd.points) > 100:
                current_world = o3d.geometry.PointCloud(current_pcd)
                current_world.transform(self.T_wc)

                current_world.estimate_normals(
                    o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))
                self.model_pcd.estimate_normals(
                    o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))

                reg = o3d.pipelines.registration.registration_icp(
                    current_world, self.model_pcd, 0.05, np.eye(4),
                    o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30),
                )

                if reg.fitness > 0.5:
                    self.T_wc = reg.transformation @ self.T_wc

                # Update model
                corrected_pcd = o3d.geometry.PointCloud(current_pcd)
                corrected_pcd.transform(self.T_wc)
                self.model_pcd += corrected_pcd
                if len(self.model_pcd.points) > 300000:
                    self.model_pcd = self.model_pcd.voxel_down_sample(0.02)

            self.keyframe_rgbd = rgbd_track
            self.T_wc_at_keyframe = self.T_wc.copy()
            self.T_kf_to_current = np.eye(4)
            self.frames_since_kf = 0

    def _associate_masks(self, masks, class_ids, frame_idx):
        assignments = {}
        for mi in range(len(class_ids)):
            mask = masks[mi]
            if mask.sum() < MASK_MIN_PIXELS:
                continue
            cent = mask_centroid(mask)
            best_score, best_id = 0, None

            for oid, obj in self.objects.items():
                if obj.class_id != class_ids[mi] or not obj.mask_history:
                    continue
                score = max(mask_iou(mask, h) for h in obj.mask_history[-3:])
                if score > best_score:
                    best_score = score
                    best_id = oid

            if best_score < IOU_THRESHOLD:
                for oid, obj in self.objects.items():
                    if obj.class_id != class_ids[mi] or not obj.centroid_history:
                        continue
                    if np.linalg.norm(cent - obj.centroid_history[-1]) < 80:
                        best_id = oid
                        break

            if best_id is None:
                best_id = self.next_id
                self.next_id += 1
                self.objects[best_id] = ObjectVolume(best_id, int(class_ids[mi]))

            obj = self.objects[best_id]
            obj.mask_history.append(mask.copy())
            if len(obj.mask_history) > 5: obj.mask_history.pop(0)
            obj.centroid_history.append(cent)
            if len(obj.centroid_history) > 5: obj.centroid_history.pop(0)
            obj.last_seen = frame_idx
            assignments[mi] = best_id
        return assignments

    def process_frame(self, idx):
        depth, rgb = load_frame(self.base_dir, idx)
        if depth is None:
            return False

        masks, class_ids = load_masks(self.base_dir, idx)
        self._track_camera(depth, rgb)
        self.camera_poses.append(self.T_wc.copy())

        # Integrate background
        bg_mask = np.ones((HEIGHT, WIDTH), dtype=np.uint8) * 255
        if masks is not None:
            for mi in range(len(class_ids)):
                bg_mask[masks[mi] > 0] = 0
        bg_d, bg_r = depth.copy(), rgb.copy()
        bg_d[bg_mask == 0] = 0
        bg_r[bg_mask == 0] = 0
        bgrgbd = make_rgbd_u16(bg_d, bg_r)
        self.bg_volume.integrate(bgrgbd, self.intrinsic, np.linalg.inv(self.T_wc))

        # Per-object integration
        if masks is not None and len(class_ids) > 0:
            assignments = self._associate_masks(masks, class_ids, idx)
            for mi, oid in assignments.items():
                m = masks[mi]
                md, mr = depth.copy(), rgb.copy()
                md[m == 0] = 0
                mr[m == 0] = 0
                self.objects[oid].integrate(md, mr, self.T_wc, self.intrinsic)

        self.frame_count += 1
        return True

    def extract_and_save(self):
        print("\n[Export] Extracting meshes...")

        def save_mesh(mesh, path, label, n_raw, obs=None):
            mesh.transform(FLIP_YZ)
            if n_raw > 60000:
                mesh = mesh.simplify_quadric_decimation(50000)
                mesh.compute_vertex_normals()
            write_ply_float32(path, mesh)
            s = f", {obs} obs" if obs else ""
            print(f"  {label}: {len(mesh.vertices)} verts, "
                  f"{len(mesh.triangles)} tris (raw: {n_raw}){s}")

        try:
            bg = self.bg_volume.extract_triangle_mesh()
            bg.compute_vertex_normals()
            save_mesh(bg, str(self.output_dir / "obj_0.ply"), "Background", len(bg.triangles))
            with open(str(self.output_dir / "obj_0_meta.txt"), 'w') as f:
                f.write("class_id 0\npose\n")
                for row in np.eye(4): f.write(" ".join(f"{v}" for v in row) + "\n")
        except Exception as e:
            print(f"  Background failed: {e}")

        for oid, obj in sorted(self.objects.items()):
            if obj.obs_count < MIN_OBS:
                print(f"  obj_{oid} (class {obj.class_id}): skip ({obj.obs_count} obs)")
                continue
            mesh = obj.extract_mesh()
            if len(mesh.vertices) == 0:
                continue
            save_mesh(mesh, str(self.output_dir / f"obj_{oid}.ply"),
                      f"obj_{oid} (class {obj.class_id})", len(mesh.triangles), obj.obs_count)
            with open(str(self.output_dir / f"obj_{oid}_meta.txt"), 'w') as f:
                f.write(f"class_id {obj.class_id}\npose\n")
                for row in np.eye(4): f.write(" ".join(f"{v:12.6g}" for v in row) + "\n")

        poses = [(FLIP_YZ @ p).tolist() for p in self.camera_poses[::5]]
        with open(str(self.output_dir / "camera_poses.json"), 'w') as f:
            json.dump({"camera_poses": poses}, f)
        print(f"  Saved {len(poses)} camera poses")

    def run(self, max_frames=None):
        n = self._find_n_frames()
        if max_frames: n = min(n, max_frames)

        print(f"[Pipeline] {n} frames, skip={FRAME_SKIP}, voxel={VOXEL_SIZE}m")
        print(f"  Track depth <{DEPTH_MAX_TRACK}m, integrate <{DEPTH_MAX_INTEGRATE}m")
        print(f"  Keyframe interval: {KEYFRAME_INTERVAL}, min_obs: {MIN_OBS}")

        t0 = time.time()
        for i in range(0, n, FRAME_SKIP):
            if not self.process_frame(i): continue
            if self.frame_count % 50 == 0:
                el = time.time() - t0
                t = self.T_wc[:3, 3]
                print(f"  Frame {i}/{n} | {self.frame_count} done | "
                      f"{len(self.objects)} obj | "
                      f"{self.frame_count / max(el, 0.01):.1f} fps | "
                      f"t=[{t[0]:.3f},{t[1]:.3f},{t[2]:.3f}]")

        el = time.time() - t0
        print(f"\n[Done] {self.frame_count} frames in {el:.1f}s, "
              f"{len(self.objects)} objects")
        self.extract_and_save()


if __name__ == "__main__":
    script_dir = Path(__file__).parent
    base_dir = Path(r"C:\Users\Eshan\Downloads\mid_fusion_data\midfusion\cup_bottle")
    output_dir = script_dir / "ui" / "public"

    max_frames = None
    if len(sys.argv) > 1:
        max_frames = int(sys.argv[1])

    for f in output_dir.glob("obj_*.ply"): f.unlink()
    for f in output_dir.glob("obj_*_meta.txt"): f.unlink()

    pipeline = FusionPipeline(base_dir, output_dir)
    pipeline.run(max_frames=max_frames)

    print("\n[Inference] Running geometric analysis...")
    from geometric_inference import build_geometric_world_model
    build_geometric_world_model(str(output_dir))
