import cv2
import numpy as np
import os
import sqlite3
import io
from datetime import datetime
from insightface.app import FaceAnalysis


class StudentInfoSystem:
    def __init__(self, db_file="student_data.db", use_gpu=True):
        """
        初始化学生信息管理系统 (基于 SQLite)
        :param db_file: 数据库文件路径
        :param use_gpu: 是否使用GPU
        """
        self.db_file = db_file

        # 1. 初始化数据库表结构
        self.init_db()

        # 2. 初始化人脸模型
        print("正在加载 AI 模型以提取特征...")
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if use_gpu else ['CPUExecutionProvider']
        self.app = FaceAnalysis(name='buffalo_l', providers=providers)
        self.app.prepare(ctx_id=0 if use_gpu else -1, det_size=(640, 640))
        print("模型加载完成。")

        # 3. 加载人脸特征缓存 (为了识别速度，将特征向量加载到内存)
        self.face_cache = self.load_face_embeddings()

    def init_db(self):
        """初始化数据库表结构"""
        conn = sqlite3.connect(self.db_file)
        cursor = conn.cursor()

        # 创建学生表 (存储基本信息和人脸特征)
        # embedding 字段存储二进制数据 (BLOB)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                face_path TEXT,
                embedding BLOB,
                gpa REAL
            )
        ''')

        # 创建考勤记录表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS attendance_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_name TEXT,
                date TEXT,
                status TEXT,
                FOREIGN KEY(student_name) REFERENCES students(name)
            )
        ''')

        conn.commit()
        conn.close()
        print("数据库连接成功，表结构已就绪。")

    def adapt_array(self, arr):
        """将 Numpy 数组转换为二进制流 (用于存入 SQLite)"""
        out = io.BytesIO()
        np.save(out, arr)
        out.seek(0)
        return out.read()

    def convert_array(self, blob):
        """将二进制流转换回 Numpy 数组 (用于从 SQLite 读取)"""
        out = io.BytesIO(blob)
        out.seek(0)
        return np.load(out)

    def load_face_embeddings(self):
        """从数据库加载所有学生的人脸特征到内存，用于快速比对"""
        cache = {}
        conn = sqlite3.connect(self.db_file)
        cursor = conn.cursor()

        cursor.execute("SELECT name, embedding FROM students")
        rows = cursor.fetchall()

        for name, blob in rows:
            if blob:
                embedding = self.convert_array(blob)
                cache[name] = embedding

        conn.close()
        print(f"已加载 {len(cache)} 个学生的人脸特征到内存缓存。")
        return cache

    def register_student(self, name, image_path, gpa):
        """
        注册学生信息
        """
        if not os.path.exists(image_path):
            print(f"错误：找不到图片文件 {image_path}")
            return

        img = cv2.imread(image_path)
        if img is None:
            print(f"无法读取图片: {image_path}")
            return

        faces = self.app.get(img)
        if len(faces) == 0:
            print(f"注册失败：在 {image_path} 中未检测到人脸")
            return

        # 获取特征向量并转换为二进制
        embedding = faces[0].embedding
        embedding_blob = self.adapt_array(embedding)

        try:
            conn = sqlite3.connect(self.db_file)
            cursor = conn.cursor()

            # 插入或更新学生信息
            cursor.execute('''
                INSERT INTO students (name, face_path, embedding, gpa)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    face_path=excluded.face_path,
                    embedding=excluded.embedding,
                    gpa=excluded.gpa
            ''', (name, image_path, embedding_blob, gpa))

            conn.commit()
            conn.close()

            # 更新内存缓存
            self.face_cache[name] = embedding
            print(f"学生 [{name}] 注册成功！GPA: {gpa}")

        except sqlite3.Error as e:
            print(f"数据库错误: {e}")

    def add_attendance_record(self, name, status="Present"):
        """
        添加考勤记录
        """
        # 简单检查学生是否存在
        if name not in self.face_cache:
            print(f"错误：系统中不存在学生 {name}，无法添加考勤。")
            return

        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        try:
            conn = sqlite3.connect(self.db_file)
            cursor = conn.cursor()

            cursor.execute('''
                INSERT INTO attendance_logs (student_name, date, status)
                VALUES (?, ?, ?)
            ''', (name, current_time, status))

            conn.commit()
            conn.close()
            print(f"[{name}] 考勤记录已保存: {status} at {current_time}")

        except sqlite3.Error as e:
            print(f"添加考勤失败: {e}")

    def get_student_info(self, name):
        """
        查询并打印学生详细信息 (联合查询)
        """
        conn = sqlite3.connect(self.db_file)
        cursor = conn.cursor()

        # 查询基本信息
        cursor.execute("SELECT face_path, gpa FROM students WHERE name=?", (name,))
        student_res = cursor.fetchone()

        if not student_res:
            print(f"查无此人: {name}")
            conn.close()
            return None

        face_path, gpa = student_res

        # 查询考勤历史
        cursor.execute("SELECT date, status FROM attendance_logs WHERE student_name=? ORDER BY date DESC", (name,))
        history = cursor.fetchall()

        conn.close()

        # 统计数据
        total_records = len(history)
        present_count = sum(1 for row in history if row[1] == 'Present')

        print(f"\n=== 学生档案: {name} ===")
        print(f"照片路径: {face_path}")
        print(f"当前绩点 (GPA): {gpa}")
        print(f"历史出勤: 共 {total_records} 次，出勤 {present_count} 次")
        print("最近3条记录:")
        for date, status in history[:3]:
            print(f"  - {date}: {status}")
        print("========================\n")

        return {
            "name": name,
            "gpa": gpa,
            "face_path": face_path,
            "history": history
        }


# ==========================================
# 测试与使用示例
# ==========================================
if __name__ == "__main__":
    # 1. 初始化管理器
    manager = StudentInfoSystem(use_gpu=True)

    # 2. 模拟注册数据
    photo_dir = "student_db_photos"
    if not os.path.exists(photo_dir):
        os.makedirs(photo_dir)
        print(f"已创建目录 {photo_dir}，请在其中放入图片文件(如 zhangsan.jpg)后再次运行。")
    else:
        # 自动扫描文件夹注册
        for filename in os.listdir(photo_dir):
            if filename.lower().endswith(('.jpg', '.png', '.jpeg')):
                name = os.path.splitext(filename)[0]
                path = os.path.join(photo_dir, filename)

                mock_gpa = round(np.random.uniform(2.0, 4.0), 2)
                manager.register_student(name, path, gpa=mock_gpa)

    # 3. 模拟考勤操作
    # 假设已有注册学生，我们取缓存中的第一个名字来测试
    if manager.face_cache:
        test_student = list(manager.face_cache.keys())[0]

        # 模拟打卡
        manager.add_attendance_record(test_student, "Present")
        manager.add_attendance_record(test_student, "Late")

        # 查询档案
        manager.get_student_info(test_student)