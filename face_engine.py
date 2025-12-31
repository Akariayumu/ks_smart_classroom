import cv2
import numpy as np
import os
import onnxruntime
#os.add_dll_directory(r"E:\Anaconda\envs\py39cuda113\Library\bin")
from insightface.app import FaceAnalysis


class FaceEngine:
    def __init__(self, use_gpu=True, det_size=(640, 640)):
        """
        初始化 AI 引擎
        """
        print(f"[AI] 系统可用推理设备: {onnxruntime.get_available_providers()}")
        print("[AI] 正在加载 InsightFace 模型...")
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if use_gpu else ['CPUExecutionProvider']
        
        # --- 方案 A: 使用 buffalo_s (轻量级，速度快，适合实时) ---
        # 仅加载检测和识别模块，跳过性别年龄等不必要的模型以提速
        #self.app = FaceAnalysis(name='buffalo_s', providers=providers, allowed_modules=['detection', 'recognition'])
        #self.app.prepare(ctx_id=0 if use_gpu else -1, det_size=(640, 640))
        #self.threshold = 0.4

        # --- 方案 B: 使用 buffalo_l (精度高，速度慢) ---
        self.app = FaceAnalysis(name='buffalo_l', providers=providers, allowed_modules=['detection', 'recognition'])
        self.app.prepare(ctx_id=0 if use_gpu else -1, det_size=(1280, 1280))
        self.threshold = 0.4
        
        # 打印当前使用的推理设备，确认是否成功调用 GPU
        print(f"[AI] 模型加载完成。请求的推理设备: {providers}")
        
        self.det_min_score = 0.5  # 增加检测置信度阈值

    def get_embedding_from_file(self, image_path):
        """
        读取图片文件并提取第一张人脸的特征
        """
        if not os.path.exists(image_path):
            print(f"[AI Error] 文件不存在: {image_path}")
            return None

        # 使用 imdecode 读取包含中文路径的图片
        img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[AI Error] 无法读取图片 (可能是格式错误): {image_path}")
            return None

        faces = self.app.get(img)
        if not faces:
            print(f"[AI Warning] 图片中未检测到人脸: {image_path}")
            return None

        # 改进：按人脸面积排序，取最大的一张脸
        faces = sorted(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]), reverse=True)
        target_face = faces[0]

        # 改进：注册时检查人脸质量
        if target_face.det_score < 0.5:
            print(f"[AI Warning] 人脸质量过低 (score={target_face.det_score:.2f}): {image_path}")
            return None

        return target_face.embedding

    def compute_sim(self, feat1, feat2):
        """计算余弦相似度"""
        norm1 = np.linalg.norm(feat1)
        norm2 = np.linalg.norm(feat2)
        return np.dot(feat1, feat2) / (norm1 * norm2)

    def detect_and_recognize(self, image_input, known_faces_dict, output_path=None):
        """
        核心功能：在图片中识别人脸
        :param image_input: 图片路径 (str) 或 OpenCV图像数组 (numpy.ndarray)
        :param known_faces_dict: 数据库加载的缓存 {name: embedding}
        :param output_path: 如果不为None，则保存画框后的图片
        :return: (识别到的名字列表, 处理后的图片数组)
        """
        detected_names, img, _ = self.detect_and_return_info(image_input, known_faces_dict)
        
        if output_path:
            # 使用 imencode 保存包含中文路径的图片
            ext = os.path.splitext(output_path)[1]
            if not ext:
                ext = ".jpg"
            is_success, im_buf_arr = cv2.imencode(ext, img)
            if is_success:
                im_buf_arr.tofile(output_path)

        return detected_names, img

    def detect_and_return_info(self, image_input, known_faces_dict):
        """
        检测并返回详细信息 (用于视频流绘制)
        :return: (detected_names, drawn_image, face_info_list)
        """
        # 1. 判断输入是路径还是图像数组
        if isinstance(image_input, str):
            # 使用 imdecode 读取包含中文路径的图片
            img = cv2.imdecode(np.fromfile(image_input, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                print(f"[AI Error] 无法读取图片: {image_input}")
                return [], None, []
        else:
            img = image_input.copy()  # 如果是数组，拷贝一份以免修改原图

        faces = self.app.get(img)

        detected_names = []
        face_info_list = []

        # print(f"[AI] 检测到 {len(faces)} 张人脸，开始比对...")

        for face in faces:
            # 过滤低质量人脸
            if face.det_score < self.det_min_score:
                continue

            box = face.bbox.astype(int)
            embedding = face.embedding

            max_sim = 0
            best_name = "Unknown"

            # 1:N 比对
            for name, db_embedding in known_faces_dict.items():
                sim = self.compute_sim(embedding, db_embedding)
                if sim > max_sim:
                    max_sim = sim
                    best_name = name

            # 判定结果
            if max_sim > self.threshold:
                display_name = best_name
                color = (0, 255, 0)  # 绿框
                detected_names.append(best_name)
            else:
                display_name = "Unknown"
                color = (0, 0, 255)  # 红框

            # 记录信息
            face_info_list.append({
                "box": box,
                "name": display_name,
                "score": max_sim,
                "color": color
            })

            # 绘图
            cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), color, 2)
            # 简易显示相似度
            label = f"{display_name} ({max_sim:.2f})"
            cv2.putText(img, label, (box[0], box[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        return detected_names, img, face_info_list

    def detect_embeddings(self, image_input):
        """检测人脸并返回每张脸的 embedding（按面积从大到小排序）。

        :param image_input: 图片路径(str) 或 OpenCV 图像(numpy.ndarray)
        :return: list[np.ndarray]
        """
        if isinstance(image_input, str):
            img = cv2.imdecode(np.fromfile(image_input, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                print(f"[AI Error] 无法读取图片: {image_input}")
                return []
        else:
            img = image_input.copy()

        faces = self.app.get(img)
        if not faces:
            return []

        # 过滤低质量人脸
        faces = [f for f in faces if f.det_score >= self.det_min_score]
        if not faces:
            return []

        # 按面积排序，保证稳定性
        faces = sorted(
            faces,
            key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]),
            reverse=True
        )

        return [f.embedding for f in faces if getattr(f, 'embedding', None) is not None]

    def detect_unknown_embeddings(self, image_input, known_faces_dict):
        """检测并识别图片中的人脸，返回被判定为 Unknown 的 embedding 列表。

        Unknown 判定逻辑与 detect_and_return_info 保持一致（基于阈值）。

        :return: list[np.ndarray]
        """
        # 1. 读图
        if isinstance(image_input, str):
            img = cv2.imdecode(np.fromfile(image_input, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                print(f"[AI Error] 无法读取图片: {image_input}")
                return []
        else:
            img = image_input.copy()

        faces = self.app.get(img)
        if not faces:
            return []

        unknown_embeddings = []
        for face in faces:
            if face.det_score < self.det_min_score:
                continue

            embedding = face.embedding
            if embedding is None:
                continue

            max_sim = 0.0
            for _, db_embedding in known_faces_dict.items():
                sim = self.compute_sim(embedding, db_embedding)
                if sim > max_sim:
                    max_sim = sim

            if max_sim <= self.threshold:
                unknown_embeddings.append(embedding)

        return unknown_embeddings

