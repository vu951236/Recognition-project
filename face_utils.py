import cv2
import numpy as np
import os
import uuid
import torch
import urllib.request
from insightface.app import FaceAnalysis
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from segment_anything import sam_model_registry, SamPredictor

class FaceSystem:
    def __init__(self):
        # 1. Kết nối Qdrant
        self.client = QdrantClient(host="localhost", port=6333)
        self._init_collections()

        # 2. Khởi tạo InsightFace
        self.face_app = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.face_app.prepare(ctx_id=0, det_size=(640, 640))

        # 3. Khởi tạo SAM & Tự động tải Weight (.pth)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.sam_checkpoint = "sam_vit_b_01ec64.pth"
        self._download_sam_weights() # Gọi hàm tự tải

        if os.path.exists(self.sam_checkpoint):
            sam = sam_model_registry["vit_b"](checkpoint=self.sam_checkpoint)
            sam.to(device=self.device)
            self.predictor = SamPredictor(sam)
        else:
            self.predictor = None

    def _download_sam_weights(self):
        """Tự động tải file checkpoint SAM nếu chưa tồn tại"""
        if not os.path.exists(self.sam_checkpoint):
            print(f"📥 Đang tải SAM weights ({self.sam_checkpoint})... Vui lòng chờ.")
            url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
            try:
                # Tạo tiến trình tải xuống đơn giản
                urllib.request.urlretrieve(url, self.sam_checkpoint)
                print("✅ Tải SAM weights thành công!")
            except Exception as e:
                print(f"❌ Lỗi khi tải SAM: {e}")

    def _init_collections(self):
        for col in ["registered_faces", "detected_faces"]:
            try:
                self.client.get_collection(col)
            except:
                self.client.create_collection(
                    collection_name=col,
                    vectors_config=VectorParams(size=512, distance=Distance.COSINE)
                )

    def _get_largest_face(self, faces):
        """Trích xuất khuôn mặt có diện tích lớn nhất (Chủ thể chính)"""
        if not faces:
            return None
        return max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))

    def register_face(self, img_cv, name, age):
        """Đăng ký: Chỉ lấy khuôn mặt to nhất"""
        faces = self.face_app.get(img_cv)
        largest_face = self._get_largest_face(faces)
        
        if largest_face is None:
            return False

        vector = largest_face.embedding.tolist()
        self.client.upsert(
            collection_name="registered_faces",
            points=[PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={"name": name, "age": age}
            )]
        )
        return True

    def process_crowd(self, img_path):
        """Xử lý đám đông: Lưu tất cả khuôn mặt phát hiện được"""
        frame = cv2.imread(img_path)
        if frame is None: return 0
        
        h_img, w_img = frame.shape[:2]
        faces = self.face_app.get(frame)
        points = []

        if not faces: return 0

        for face in faces:
            bbox = face.bbox.astype(int)
            fx1, fy1 = max(0, bbox[0]), max(0, bbox[1])
            fx2, fy2 = min(w_img, bbox[2]), min(h_img, bbox[3])

            vector = face.embedding.tolist()
            points.append(PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "original_path": img_path,
                    "bbox": [int(fx1), int(fy1), int(fx2), int(fy2)]
                }
            ))

        if points:
            self.client.upsert(collection_name="detected_faces", points=points)
        return len(points)