import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
import json
import os
import numpy as np

def main():
    json_path = r"C:\Users\Eshan\Downloads\mid_fusion_data\midfusion_output\geometric_world_model.json"
    out_dir = r"C:\Users\Eshan\Downloads\mid_fusion_data\midfusion_output"
    
    if not os.path.exists(json_path):
        print("JSON not found!")
        return

    with open(json_path, 'r') as f:
        world_model = json.load(f)

    # Initialize GUI
    gui.Application.instance.initialize()
    w = gui.Application.instance.create_window("Geometric Inference Viewer", 1280, 720)
    
    widget3d = gui.SceneWidget()
    widget3d.scene = rendering.Open3DScene(w.renderer)
    w.add_child(widget3d)

    mat = rendering.MaterialRecord()
    mat.shader = "defaultLit"  # Shade it like a solid 3D object

    colors = [
        [0.8, 0.3, 0.3], # Red
        [0.3, 0.8, 0.3], # Green
        [0.3, 0.3, 0.8], # Blue
        [0.8, 0.8, 0.3], # Yellow
        [0.3, 0.8, 0.8], # Cyan
        [0.8, 0.3, 0.8], # Magenta
    ]
    color_idx = 0

    all_geoms = []
    
    # Also attempt to load background obj_0
    bg_ply = f"{out_dir}/obj_0.ply"
    bg_meta = f"{out_dir}/obj_0_meta.txt"
    if os.path.exists(bg_ply) and os.path.exists(bg_meta):
        mesh_bg = o3d.io.read_triangle_mesh(bg_ply)
        if len(mesh_bg.vertices) > 0:
            with open(bg_meta) as f:
                lines = f.read().splitlines()
            pose = np.array([[float(x) for x in l.split()] for l in lines[2:6]])
            mesh_bg.transform(pose)
            mesh_bg.compute_vertex_normals()
            mesh_bg.paint_uniform_color([0.75, 0.75, 0.75]) # Gray room
            widget3d.scene.add_geometry("obj_0", mesh_bg, mat)
            all_geoms.append(mesh_bg)

    for obj_id_str, data in world_model.items():
        if not data.get("geometry"):
            continue
            
        oid = obj_id_str.split("_")[1]
        ply_path = f"{out_dir}/obj_{oid}.ply"
        meta_path = f"{out_dir}/obj_{oid}_meta.txt"
        
        if not os.path.exists(ply_path) or not os.path.exists(meta_path):
            continue
            
        mesh = o3d.io.read_triangle_mesh(ply_path)
        if len(mesh.vertices) == 0:
            continue
            
        with open(meta_path) as f:
            lines = f.read().splitlines()
        pose = np.array([[float(x) for x in l.split()] for l in lines[2:6]])
        mesh.transform(pose)
        mesh.compute_vertex_normals()
        
        mesh.paint_uniform_color(colors[color_idx % len(colors)])
        color_idx += 1
        
        all_geoms.append(mesh)
        widget3d.scene.add_geometry(f"obj_{oid}", mesh, mat)
        
        # We can disable bbox to make the view cleaner, but keep labels
        class_id = data["class_id"]
        occl = data["occlusion"]
        acc = data["accessibility"]["directional_accessibility"]
        
        text = f"Obj {oid} (Class {class_id})\n"
        text += f"Occ: {occl['occlusion_type']} by {occl['occluded_by']}\n"
        text += f"Acc: T:{acc.get('top',0)} F:{acc.get('front',0)} L:{acc.get('left',0)}"
        
        centroid = data["geometry"]["centroid_xyz"]
        # Offset label slightly above the object to avoid overlap
        label_pos = [centroid[0], centroid[1] + 0.1, centroid[2]]
        
        label = widget3d.add_3d_label(label_pos, text)
        label.color = gui.Color(1.0, 1.0, 1.0)
        label.scale = 1.0

    if all_geoms:
        combined_bbox = all_geoms[0].get_axis_aligned_bounding_box()
        for g in all_geoms[1:]:
            combined_bbox += g.get_axis_aligned_bounding_box()
        widget3d.setup_camera(60, combined_bbox, combined_bbox.get_center())
        # Tweak camera position to look down like the paper
        center = combined_bbox.get_center()
        eye = center + np.array([0, 1.5, 2.0])
        up = np.array([0, -1, 0])
        widget3d.scene.camera.look_at(center, eye, up)

    gui.Application.instance.run()

if __name__ == "__main__":
    main()
