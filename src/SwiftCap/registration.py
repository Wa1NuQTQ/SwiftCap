from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from trimesh.registration import nricp_sumner, procrustes

from .coordinates import UVAtlas


class EyeRegistration:
    EYES = (
        (slice(3931, 4477), 4051, 238),  # 左眼。
        (slice(4477, 5023), 4597, 247),  # 右眼。
    )

    @staticmethod
    def fit_iris(keypoints, iris_id, head_forward):
        point_ids = keypoints[:, 0]
        center_rows = keypoints[point_ids == iris_id]
        # The next eight IDs are iris rim points. Column 5 counts observations.
        rim_rows = keypoints[
            (point_ids > iris_id) & (point_ids <= iris_id + 8) & (keypoints[:, 5] >= 10)
        ]
        if len(center_rows) == 0 or len(rim_rows) < 3:
            return None

        center_mm = center_rows[0, 1:4]
        rim_mm = rim_rows[:, 1:4]
        rim_mean_mm = rim_mm.mean(axis=0)
        _, _, axes = np.linalg.svd(rim_mm - rim_mean_mm, full_matrices=False)
        normal = axes[-1]

        if normal @ head_forward < 0:
            normal = -normal
        return center_mm / 1000, normal

    def register(self, vertices_world_m, template_to_world, head_to_world, keypoints):
        template_axis = template_to_world[:3, 2]
        head_forward = head_to_world[:, 2]
        gaze_valid = np.zeros(len(self.EYES), dtype=bool)
        for eye_index, (eye_slice, iris_vertex_index, ava_iris_id) in enumerate(
            self.EYES
        ):
            iris = self.fit_iris(keypoints, ava_iris_id, head_forward)
            if iris is None:
                continue
            iris_center_m, iris_normal = iris
            rotation, _ = Rotation.align_vectors(iris_normal, template_axis)
            offsets_m = (
                vertices_world_m[eye_slice] - vertices_world_m[iris_vertex_index]
            )
            vertices_world_m[eye_slice] = iris_center_m + rotation.apply(offsets_m)
            gaze_valid[eye_index] = True
        return gaze_valid


class FaceRegistration:
    def __init__(
        self,
        template_m,
        export_indices,
        skin_faces,
        ava_skin_faces,
        match_indices,
        match_weights,
    ):
        self.template_m = template_m
        self.skin_faces = skin_faces
        self.ava_skin_faces = ava_skin_faces

        skin_vertex_count = skin_faces.max() + 1
        self.flame_skin_indices = export_indices[:skin_vertex_count]

        self.skin_anchor_indices = match_indices[:, 0]
        self.ava_triangle_indices = match_indices[:, 1:]
        self.match_weights = match_weights
        flame_anchor_indices = self.flame_skin_indices[self.skin_anchor_indices]
        self.flame_anchors_m = template_m[flame_anchor_indices]

    def register(self, ava_vertices_world_mm):
        """Fit face skin in world meters and return the initial template-to-world fit."""
        ava_vertices_m = ava_vertices_world_mm / 1000
        ava_triangles_m = ava_vertices_m[self.ava_triangle_indices]
        ava_anchors_m = (ava_triangles_m * self.match_weights[..., None]).sum(axis=1)

        template_to_world, _, _ = procrustes(
            self.flame_anchors_m, ava_anchors_m, reflection=False
        )
        vertices_world_m = trimesh.transform_points(self.template_m, template_to_world)

        flame_skin = trimesh.Trimesh(
            vertices_world_m[self.flame_skin_indices], self.skin_faces, process=False
        )
        ava_skin = trimesh.Trimesh(ava_vertices_m, self.ava_skin_faces, process=False)
        vertices_world_m[self.flame_skin_indices] = nricp_sumner(
            flame_skin,
            ava_skin,
            source_landmarks=self.skin_anchor_indices,
            target_positions=ava_anchors_m,
        )
        return vertices_world_m, template_to_world


class FLAMERegistration:
    ASSETS = UVAtlas.ASSETS

    def __init__(self):
        asset_dir = self.ASSETS
        self.template = np.load(asset_dir / "template_vertices.npy")
        self.export_indices = np.load(asset_dir / "export_indices.npy")
        self.export_faces = np.load(asset_dir / "export_faces.npy")
        self.export_uv = np.load(asset_dir / "export_uv.npy")
        self.face_registration = FaceRegistration(
            template_m=self.template,
            export_indices=self.export_indices,
            skin_faces=np.load(asset_dir / "flame_skin_faces.npy"),
            ava_skin_faces=np.load(asset_dir / "ava_skin_faces.npy"),
            match_indices=np.load(asset_dir / "match_indices.npy"),
            match_weights=np.load(asset_dir / "match_weights.npy"),
        )
        self.eye_registration = EyeRegistration()

    def __call__(self, ava_vertices_world_mm):
        """Fit face skin to AVA world coordinates given in millimeters."""
        vertices_world_m, _ = self.face_registration.register(ava_vertices_world_mm)
        return vertices_world_m

    def register_frame(self, vertices_path, head_pose_path, keypoints_path):
        """Return the registered FLAME vertices in world meters and per-eye validity."""
        ava_vertices_head_mm = trimesh.load(vertices_path, process=False).vertices
        head_to_world = np.loadtxt(head_pose_path)
        ava_keypoints = np.load(keypoints_path)

        ava_vertices_world_mm = (
            ava_vertices_head_mm @ head_to_world[:, :3].T + head_to_world[:, 3]
        )
        vertices_world_m, template_to_world = self.face_registration.register(
            ava_vertices_world_mm
        )

        gaze_valid = self.eye_registration.register(
            vertices_world_m, template_to_world, head_to_world, ava_keypoints
        )
        return vertices_world_m, gaze_valid

    def export(self, path, vertices):
        export_mesh = trimesh.Trimesh(
            vertices[self.export_indices],
            self.export_faces,
            process=False,
            visual=trimesh.visual.TextureVisuals(uv=self.export_uv),
        )
        export_mesh.export(path, mtl_name=Path(path).with_suffix(".mtl").name)
