import batch_face
import cv2
import numpy as np
import torch

from .coordinates import PhotoGrid


class FaceDetector:
    def __init__(self, gpu_id, threshold):
        self.model = batch_face.RetinaFace(gpu_id=gpu_id)
        self.threshold = threshold

    def __call__(self, images):
        return self.model(
            images,
            return_dict=True,
            cv=True,
            threshold=self.threshold,
        )


class FaceParser:
    FACE_LABELS = (1, 2, 3, 4, 5, 6, 7, 9)

    def __init__(self, gpu_id):
        self.model = batch_face.FarlParser(gpu_id=gpu_id, name="farl/lapa/448")

    def __call__(self, images, faces):
        parsed_views = self.model(list(images), faces, return_keys=["seg_preds"])
        return np.stack([
            np.isin(view[0]["seg_preds"], self.FACE_LABELS) for view in parsed_views
        ])


class PoseEstimator:
    def __init__(self, gpu_id):
        self.model = batch_face.SixDRep(gpu_id=gpu_id)

    def __call__(self, faces, images):
        return self.model(
            faces,
            images,
            batch_size=len(images),
            update_dict=False,
            input_face_type="dict",
        )


class FaceCropper:
    def __init__(self, size):
        self.size = size

    def __call__(self, images, masks):
        crops = []
        crop_masks = []
        for image, mask in zip(images, masks):
            crop, crop_mask = self.crop_face(image, mask)
            crops.append(crop)
            crop_masks.append(crop_mask)
        return np.stack(crops), np.stack(crop_masks)[..., None]

    def crop_face(self, image, face_mask):
        face_mask = np.asarray(face_mask, dtype=bool)
        ys, xs = face_mask.nonzero()
        if not xs.size:
            raise ValueError("Cannot crop an empty face mask")

        x0, x1 = xs.min(), xs.max() + 1
        y0, y1 = ys.min(), ys.max() + 1
        side = max(x1 - x0, y1 - y0)

        left = int(round((x0 + x1 - side) / 2))
        top = int(round((y0 + y1 - side) / 2))
        right, bottom = left + side, top + side
        height, width = image.shape[:2]
        rows = slice(max(top, 0), min(bottom, height))
        cols = slice(max(left, 0), min(right, width))
        crop = image[rows, cols]
        crop_mask = face_mask[rows, cols].astype(np.uint8)

        padding = (
            max(0, -top), max(0, bottom - height),
            max(0, -left), max(0, right - width),
        )
        if any(padding):
            crop = cv2.copyMakeBorder(crop, *padding, cv2.BORDER_CONSTANT, value=0)
            crop_mask = cv2.copyMakeBorder(crop_mask, *padding, cv2.BORDER_CONSTANT, value=0)

        size = (self.size, self.size)
        crop = cv2.resize(crop, size, interpolation=cv2.INTER_LINEAR)
        crop_mask = cv2.resize(crop_mask, size, interpolation=cv2.INTER_NEAREST).astype(bool)
        return crop, crop_mask


class Preprocess:
    """Detect and parse one face per view, then prepare ordered 512-pixel crops."""

    def __init__(self, device, estimate_pose=True):
        gpu_id = self.get_gpu_id(device)
        self.face_detector = FaceDetector(gpu_id=gpu_id, threshold=0.8)
        self.face_parser = FaceParser(gpu_id=gpu_id)
        self.pose_estimator = PoseEstimator(gpu_id=gpu_id) if estimate_pose else None
        self.face_cropper = FaceCropper(size=PhotoGrid.SIZE)

    @staticmethod
    def get_gpu_id(device):
        device = torch.device(device)
        if device.type == "cpu":
            return -1
        return torch.cuda.current_device() if device.index is None else device.index

    def __call__(self, images):
        images = np.asarray(images)
        faces = self.face_detector(images)
        missing = [index for index, detected in enumerate(faces) if not detected]
        if missing:
            raise ValueError(f"No face detected in input views {missing}")
        poses = self.pose_estimator(faces, images) if self.pose_estimator else None
        masks = self.face_parser(images, faces)
        crops, face_masks = self.face_cropper(images, masks)
        return {
            "images": crops,
            "face_masks": face_masks,
            "poses": poses,
        }
