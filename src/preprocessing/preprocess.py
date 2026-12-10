import batch_face
import cv2
import numpy as np
import torch


class FaceParser:
    def __init__(self, gpu_id):
        self.model = batch_face.FarlParser(gpu_id=gpu_id, name="farl/lapa/448")

    def __call__(self, image, face):
        parsed = self.model([image], [[face]], return_keys=["seg_preds"])
        labels = parsed[0][0]["seg_preds"].astype(np.uint8)
        # 与训练缓存一致，LaPa 的口腔内部和头发归为背景，保留眼睛。
        labels[(labels == 8) | (labels == 10)] = 0
        return labels


class FaceCropper:
    def __init__(self, size):
        self.size = size

    def __call__(self, image, labels):
        x, y, width, height = cv2.boundingRect(labels)
        side = max(width, height)
        left = round(x + (width - side) / 2)
        top = round(y + (height - side) / 2)

        shift = np.float32([[1, 0, -left], [0, 1, -top]])
        crop = cv2.warpAffine(image, shift, (side, side), flags=cv2.INTER_NEAREST)
        crop_labels = cv2.warpAffine(labels, shift, (side, side), flags=cv2.INTER_NEAREST)
        size = (self.size, self.size)
        crop = cv2.resize(crop, size, interpolation=cv2.INTER_LINEAR)
        crop_labels = cv2.resize(crop_labels, size, interpolation=cv2.INTER_NEAREST_EXACT)
        return crop, crop_labels


class Preprocess:
    def __init__(self, device="cuda:0"):
        device = torch.device(device)
        gpu_id = -1 if device.type == "cpu" else device.index
        self.face_detector = batch_face.RetinaFace(gpu_id=gpu_id)
        self.face_parser = FaceParser(gpu_id=gpu_id)
        self.face_cropper = FaceCropper(size=512)

    def __call__(self, images):
        """按视角顺序接收 uint8 RGB 照片，输出 512×512 裁剪图和对应的解析图、前景。"""
        crops, labels = [], []
        for image in images:
            # 训练数据逐张检测。cv=True 将 RGB 转成 RetinaFace 使用的 BGR。
            faces = self.face_detector(image, return_dict=True, cv=True, threshold=0.8)
            photo_labels = self.face_parser(image, faces[0])
            crop, crop_labels = self.face_cropper(image, photo_labels)
            crops.append(crop)
            labels.append(crop_labels)
        labels = np.stack(labels)[:, None]
        return {
            "images": np.stack(crops),
            "input_parse": labels,
            "input_mask": labels != 0,
        }
