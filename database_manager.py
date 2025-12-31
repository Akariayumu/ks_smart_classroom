import sqlite3
import numpy as np
import io
from datetime import datetime


class StudentDB:
    def __init__(self, db_file="student_data.db"):
        self.db_file = db_file
        self.init_db()

    def init_db(self):
        """初始化数据库表结构"""
        with sqlite3.connect(self.db_file) as conn:
            cursor = conn.cursor()
            # 学生基本信息表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS students (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    face_path TEXT,
                    embedding BLOB,
                    gpa REAL,
                    last_called_time TEXT
                )
            ''')
            # 尝试添加 last_called_time 列 (如果表已存在但列不存在)
            try:
                cursor.execute("ALTER TABLE students ADD COLUMN last_called_time TEXT")
            except sqlite3.OperationalError:
                pass # 列已存在

            # 考勤记录表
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

    def _adapt_array(self, arr):
        """Helper: Numpy -> Binary"""
        out = io.BytesIO()
        np.save(out, arr)
        out.seek(0)
        return out.read()

    def _convert_array(self, blob):
        """Helper: Binary -> Numpy"""
        out = io.BytesIO(blob)
        out.seek(0)
        return np.load(out)

    def add_student(self, name, face_path, embedding, gpa):
        """注册或更新学生信息"""
        embedding_blob = self._adapt_array(embedding)
        try:
            with sqlite3.connect(self.db_file) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO students (name, face_path, embedding, gpa)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(name) DO UPDATE SET
                        face_path=excluded.face_path,
                        embedding=excluded.embedding,
                        gpa=excluded.gpa
                ''', (name, face_path, embedding_blob, gpa))
                conn.commit()
            return True
        except sqlite3.Error as e:
            print(f"[DB Error] 注册失败: {e}")
            return False

    def log_attendance(self, name, status="Present"):
        """记录考勤"""
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            with sqlite3.connect(self.db_file) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO attendance_logs (student_name, date, status)
                    VALUES (?, ?, ?)
                ''', (name, current_time, status))
                conn.commit()
            return True, current_time
        except sqlite3.Error as e:
            print(f"[DB Error] 考勤记录失败: {e}")
            return False, None

    def get_all_embeddings(self):
        """获取所有学生的人脸特征用于缓存 (Name: Embedding)"""
        cache = {}
        with sqlite3.connect(self.db_file) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT name, embedding FROM students")
            rows = cursor.fetchall()
            for name, blob in rows:
                if blob:
                    cache[name] = self._convert_array(blob)
        return cache

    def get_student_details(self, name):
        """获取学生完整档案（含历史考勤）"""
        with sqlite3.connect(self.db_file) as conn:
            cursor = conn.cursor()

            # 基础信息
            cursor.execute("SELECT face_path, gpa FROM students WHERE name=?", (name,))
            basic = cursor.fetchone()
            if not basic:
                return None

            # 历史记录
            cursor.execute("SELECT date, status FROM attendance_logs WHERE student_name=? ORDER BY date DESC", (name,))
            history = cursor.fetchall()

            return {
                "name": name,
                "face_path": basic[0],
                "gpa": basic[1],
                "history": history
            }

    def delete_student(self, name):
        """删除学生及其考勤记录"""
        try:
            with sqlite3.connect(self.db_file) as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM attendance_logs WHERE student_name=?", (name,))
                cursor.execute("DELETE FROM students WHERE name=?", (name,))
                conn.commit()
            return True
        except sqlite3.Error as e:
            print(f"[DB Error] 删除失败: {e}")
            return False

    def get_all_students(self):
        """获取所有学生列表"""
        with sqlite3.connect(self.db_file) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id, name, face_path, gpa FROM students")
            rows = cursor.fetchall()
            students = []
            for row in rows:
                students.append({
                    "id": row[0],
                    "name": row[1],
                    "face_path": row[2],
                    "gpa": row[3]
                })
            return students

    def get_all_students_with_stats(self):
        """获取所有学生及其统计信息 (用于随机点名)"""
        with sqlite3.connect(self.db_file) as conn:
            cursor = conn.cursor()
            
            # 获取学生基本信息
            cursor.execute("SELECT name, gpa, last_called_time FROM students")
            students_rows = cursor.fetchall()
            
            result = []
            for name, gpa, last_called_time in students_rows:
                # 获取缺勤次数
                cursor.execute("SELECT COUNT(*) FROM attendance_logs WHERE student_name=? AND status='Absent'", (name,))
                absences = cursor.fetchone()[0]
                
                result.append({
                    "name": name,
                    "gpa": gpa if gpa else 3.0, # 默认 GPA
                    "last_called_time": last_called_time,
                    "absences": absences
                })
            return result

    def update_last_called(self, name):
        """更新学生最后被点名的时间"""
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            with sqlite3.connect(self.db_file) as conn:
                cursor = conn.cursor()
                cursor.execute("UPDATE students SET last_called_time=? WHERE name=?", (current_time, name))
                conn.commit()
            return True
        except sqlite3.Error as e:
            print(f"[DB Error] 更新点名时间失败: {e}")
            return False

    def get_all_attendance(self):
        """获取所有考勤记录"""
        with sqlite3.connect(self.db_file) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id, student_name, date, status FROM attendance_logs ORDER BY date DESC")
            rows = cursor.fetchall()
            logs = []
            for row in rows:
                logs.append({
                    "id": row[0],
                    "student_name": row[1],
                    "date": row[2],
                    "status": row[3]
                })
            return logs
