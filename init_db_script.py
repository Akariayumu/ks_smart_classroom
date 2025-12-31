import os
import random
import sqlite3
import argparse
from datetime import datetime, timedelta
from database_manager import StudentDB
from face_engine import FaceEngine

def create_dummy_history(db_file, student_name, num_records=5):
    """直接操作数据库插入历史考勤记录"""
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()

    statuses = ["Present", "Present", "Present", "Late", "Absent"]

    for i in range(num_records):
        # 生成过去30天内的随机时间
        days_ago = random.randint(0, 30)
        hours = random.randint(8, 18)
        minutes = random.randint(0, 59)
        dt = datetime.now() - timedelta(days=days_ago)
        dt = dt.replace(hour=hours, minute=minutes, second=0)
        date_str = dt.strftime("%Y-%m-%d %H:%M:%S")

        status = random.choice(statuses)

        cursor.execute('''
            INSERT INTO attendance_logs (student_name, date, status)
            VALUES (?, ?, ?)
        ''', (student_name, date_str, status))

    conn.commit()
    conn.close()
    print(f"  - 已生成 {num_records} 条历史考勤记录")

def register_folder(db, engine, face_dir):
    allowed_exts = {'.jpg', '.jpeg', '.png'}
    if not os.path.isdir(face_dir):
        print(f"错误: 目录不存在: {face_dir}")
        return 0

    # 获取已注册学生列表
    existing_students = set()
    try:
        with sqlite3.connect(db.db_file) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM students")
            existing_students = {row[0] for row in cursor.fetchall()}
    except Exception as e:
        print(f"读取数据库失败: {e}")

    print(f"数据库中已有 {len(existing_students)} 名学生。")

    files = sorted(os.listdir(face_dir))
    success_count = 0
    for filename in files:
        name_root, ext = os.path.splitext(filename)
        if ext.lower() not in allowed_exts:
            continue
        if name_root.strip() == "":
            continue

        name = name_root  # 以文件名（不含扩展名）作为姓名

        if name in existing_students:
            # print(f"跳过已注册: {name}")
            continue

        image_path = os.path.join(face_dir, filename)
        if not os.path.isfile(image_path):
            continue

        print(f"正在处理: {filename} -> 学生姓名: {name} ...")

        embedding = engine.get_embedding_from_file(image_path)

        if embedding is None:
            print(f"错误: 无法从 {image_path} 提取人脸特征，跳过。")
            continue

        # 生成虚拟GPA (2.0 - 4.0)
        gpa = round(random.uniform(2.0, 4.0), 2)
        
        # 生成随机的上次点名时间 (过去 0-7 天)
        days_ago = random.uniform(0, 7)
        last_called = (datetime.now() - timedelta(days=days_ago)).strftime("%Y-%m-%d %H:%M:%S")

        if db.add_student(name, image_path, embedding, gpa):
            # 手动更新 last_called_time (因为 add_student 还没支持这个字段)
            with sqlite3.connect(db.db_file) as conn:
                conn.execute("UPDATE students SET last_called_time=? WHERE name=?", (last_called, name))
                conn.commit()
                
            print(f"注册成功: {name} (GPA: {gpa})")
            create_dummy_history(db.db_file, name)
            success_count += 1
            existing_students.add(name)
        else:
            print(f"注册失败: {name}")

    return success_count

def main():
    parser = argparse.ArgumentParser(description="初始化并注册照片文件夹中的所有学生照片（以文件名为姓名）")
    parser.add_argument('--face-dir', type=str, default="sangiin_member_photos",
                        help="照片文件夹，默认 `sangiin_member_photos`")
    parser.add_argument('--classroom-dir', type=str, default="classroom",
                        help="教室目录，默认 `classroom`")
    args = parser.parse_args()

    face_dir = args.face_dir
    classroom_dir = args.classroom_dir

    if not os.path.exists(face_dir):
        os.makedirs(face_dir)
        print(f"已创建目录: `{face_dir}`")
        print(f"请将照片放入 `{face_dir}` 目录中，文件名将作为学生姓名（去掉扩展名）。")

    if not os.path.exists(classroom_dir):
        os.makedirs(classroom_dir)
        print(f"已创建目录: `{classroom_dir}`")

    print("正在初始化 AI 引擎...")
    try:
        engine = FaceEngine(use_gpu=True)
    except Exception as e:
        print(f"GPU初始化遇到问题，尝试使用CPU: {e}")
        engine = FaceEngine(use_gpu=False)

    db = StudentDB()

    print("\n开始注册学生...")
    success_count = register_folder(db, engine, face_dir)

    print("\n初始化脚本运行结束。")
    if success_count == 0:
        print(f"提示: 未成功注册任何学生。请确保 `{face_dir}` 目录下存在图片文件（.jpg/.jpeg/.png）。")

if __name__ == "__main__":
    main()