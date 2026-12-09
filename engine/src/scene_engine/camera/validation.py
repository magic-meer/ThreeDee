"""COLMAP registration quality checks."""

from __future__ import annotations

from scene_engine.contracts import ColmapSummary


def validate_colmap_registration(
    total_images: int,
    registered_images: int,
    sparse_points_count: int,
    min_registered_ratio: float = 0.5,
) -> ColmapSummary:
    """Fail when COLMAP exits cleanly but registration or sparse output is insufficient."""
    if isinstance(total_images, bool) or total_images < 1:
        raise ValueError("COLMAP registration insufficient: total_images must be positive")
    if isinstance(registered_images, bool) or registered_images < 0 or registered_images != int(registered_images):
        raise ValueError("COLMAP registration insufficient: registered_images must be a non-negative integer")
    if isinstance(total_images, bool) or total_images != int(total_images):
        raise ValueError("COLMAP registration insufficient: total_images must be an integer")
    if registered_images > total_images:
        raise ValueError("COLMAP registration insufficient: registered_images exceeds total_images")
    if isinstance(sparse_points_count, bool) or sparse_points_count < 0 or sparse_points_count != int(sparse_points_count):
        raise ValueError("COLMAP registration insufficient: sparse_points_count must be a non-negative integer")
    if not 0.0 <= min_registered_ratio <= 1.0:
        raise ValueError("min_registered_ratio must be in [0, 1]")

    registered_ratio = float(registered_images) / float(total_images)
    if registered_ratio < min_registered_ratio:
        raise ValueError(
            "COLMAP registration insufficient: "
            f"registered {registered_images}/{total_images} images (ratio={registered_ratio:.3f}); "
            f"required ratio={min_registered_ratio:.3f}. Check image overlap, sharpness, exposure, and COLMAP matching."
        )
    if sparse_points_count == 0:
        raise ValueError(
            "COLMAP registration failed: empty sparse point cloud. "
            "Check image overlap, texture, sharpness, exposure, camera model, and feature matching."
        )

    return ColmapSummary(
        executed=True,
        succeeded=True,
        registered_images=int(registered_images),
        total_images=int(total_images),
        sparse_points=int(sparse_points_count),
        camera_model="OPENCV",
        coordinate_convention="opengl_nerfstudio",
        error_message=None,
    )
