import cv2
import os
import time
from flask import Flask, render_template, Response, jsonify, request, session, redirect, url_for, send_from_directory
from database_manager import StudentDB
from face_engine import FaceEngine
from openai import OpenAI
import uuid
import random
from datetime import datetime
from threading import Lock, Thread
from queue import Queue


app = Flask(__name__)
app.secret_key = 'your_secret_key'  # 用于session加密

# --- OpenAI 配置 ---
# 请确保您已将 API Key 存储在环境变量 ARK_API_KEY 中
# 初始化Ark客户端，从环境变量中读取您的API Key
client = OpenAI(
    # 此为默认路径，您可根据业务所在地域进行配置
    base_url="https://ark.cn-beijing.volces.com/api/v3",
    # 从环境变量中获取您的 API Key。此为默认方式，您可根据需要进行修改
    api_key=os.environ.get("ARK_API_KEY", "e650df32-b1be-4580-b754-6f11fc4f819f"),
)

# --- 全局变量 ---
camera = None  # 摄像头对象
camera_lock = Lock()  # 摄像头线程锁
db = None  # 数据库对象
engine = None  # AI 引擎对象
engine_lock = Lock() # 引擎线程锁 (保护 engine)
unknown_lock = Lock()  # 未知人员去重集合锁（推理线程/点名接口并发访问）
known_embeddings = {}  # 内存缓存
QUESTION_STORE = {} # 存储问题答案
is_inference_running = False  # 实时推理状态
current_session_students = set()  # 当前课程已到学生集合（仅名单内/已识别）

# 未知人员去重统计：存储一组临时“未知身份”(embedding + last_seen)
unknown_identities = []  # list[dict(embedding=np.ndarray, last_seen=float)]
UNKNOWN_DEDUP_SIM_THRESHOLD = 0.58  # Unknown 之间的相似度阈值（越大越严格，建议 0.55~0.65）
UNKNOWN_TTL_SECONDS = 30.0          # Unknown 身份的超时时间（秒）。超过该时间后同一个人再次出现会被计为“新未知人”

output_frame = None # 全局视频帧 (用于显示)
raw_frame = None # 全局原始帧 (用于点名)
last_face_info = [] # 全局推理结果缓存 (box, name, color)
inference_frame_queue = Queue(maxsize=1) # 推理任务队列 (只存最新一帧)
MAX_INFERENCE_FPS = 30 # 限制最大推理帧率 (建议 5-10 FPS)

# 存储最后一次点名的结果图片路径 (用于在网页显示)
LAST_RESULT_PATH = "static/last_result.jpg"


def init_system():
    global db, engine, known_embeddings, camera, MAX_INFERENCE_FPS

    # 允许在单元测试/导入时跳过硬件与模型初始化
    if os.environ.get("SKIP_INIT_SYSTEM") == "1":
        print("[Init] SKIP_INIT_SYSTEM=1, skipping system initialization")
        return

    # 防止重复初始化（例如被多次 import）
    if db is not None and engine is not None:
        return

    # 1. 确保静态文件夹存在 (用于存放网页图片)
    if not os.path.exists("static"):
        os.makedirs("static")

    # 2. 初始化数据库和AI
    print("正在初始化系统组件...")
    db = StudentDB("student_data.db")
    
    # 初始化 AI 引擎 (单实例)
    print("初始化 AI 引擎...")
    engine = FaceEngine(use_gpu=True)
    
    # 3. 加载特征缓存
    known_embeddings = db.get_all_embeddings()
    print(f"已加载 {len(known_embeddings)} 名学生信息。")

    # 4. 打开摄像头 (0通常是默认摄像头)
    #camera = cv2.VideoCapture(0)
    # 若要使用测试视频，请注释掉上面一行，并取消下面一行的注释，修改视频路径
    camera = cv2.VideoCapture("./classroom/test.mp4")

    if not camera.isOpened():
        print("警告：无法打开摄像头！请检查设备连接。")
    else:
        # 自动获取视频帧率并设置推理限制
        video_fps = camera.get(cv2.CAP_PROP_FPS)
        if video_fps > 0:
            # 策略：将推理帧率限制为视频帧率的 1/3，且不超过 15 FPS
            # 例如：30 FPS 视频 -> 10 FPS 推理
            #      60 FPS 视频 -> 15 FPS 推理
            MAX_INFERENCE_FPS = min(int(video_fps / 3), 15)
            # 确保至少为 1
            MAX_INFERENCE_FPS = max(1, MAX_INFERENCE_FPS)
            print(f"[Config] 检测到视频帧率: {video_fps:.1f} FPS. 自动设置推理帧率限制为: {MAX_INFERENCE_FPS} FPS")
        else:
            print("[Config] 无法检测视频帧率，使用默认限制: 5 FPS")
            MAX_INFERENCE_FPS = 5
    
    # 启动后台线程读取摄像头
    t_cam = Thread(target=update_camera, daemon=True)
    t_cam.start()
    
    # 启动后台线程进行推理
    t_inf = Thread(target=inference_worker, daemon=True)
    t_inf.start()


def inference_worker():
    """后台线程：专门负责 AI 推理"""
    global last_face_info, current_session_students, engine, is_inference_running

    print("推理线程已启动")
    while True:
        loop_start_time = time.time()
        try:
            # 获取待推理的帧 (阻塞等待，直到有新帧)
            frame = inference_frame_queue.get()

            if not is_inference_running:
                # 如果推理已关闭，丢弃任务
                continue

            # 执行推理 (加锁保护 engine)
            with engine_lock:
                detected_names, _, face_info_list = engine.detect_and_return_info(frame, known_embeddings)

            # 更新全局结果
            last_face_info = face_info_list

            # 实时更新到课名单（仅名单内）
            for name in detected_names:
                if name != "Unknown":
                    current_session_students.add(name)

        except Exception as e:
            print(f"Inference worker error: {e}")
            time.sleep(0.1)

        # 限制推理速度，避免占用过多资源
        elapsed = time.time() - loop_start_time
        wait_time = (1.0 / MAX_INFERENCE_FPS) - elapsed
        if wait_time > 0:
            time.sleep(wait_time)


def update_camera():
    """后台线程：持续读取摄像头并更新全局帧"""
    global output_frame, raw_frame, camera, current_session_students, last_face_info
    
    fps_start_time = time.time()
    fps_counter = 0
    current_fps = 0

    while True:
        t0 = time.time()
        with camera_lock:
            if camera is None or not camera.isOpened():
                time.sleep(1)
                continue
            success, frame = camera.read()
            if not success:
                # 尝试重置视频流
                camera.set(cv2.CAP_PROP_POS_FRAMES, 0)
                success, frame = camera.read()
        
        if success:
            # 优化：调整分辨率以提高处理速度 (限制最大宽度为 1280)
            h, w = frame.shape[:2]
            if w > 1280:
                scale = 1280 / w
                new_h = int(h * scale)
                frame = cv2.resize(frame, (1280, new_h))

            # 保存原始帧
            raw_frame = frame.copy()
            
            # 如果开启了推理，尝试发送给推理线程
            if is_inference_running:
                # 如果队列空 (说明推理线程空闲)，则放入新帧
                # 如果队列满 (说明推理线程忙)，则跳过本帧 (丢帧策略)
                if inference_frame_queue.empty():
                    try:
                        inference_frame_queue.put_nowait(frame.copy())
                    except:
                        pass
                
                # 在每一帧上绘制 (使用全局缓存的框)
                # 注意：last_face_info 可能被推理线程更新
                current_info = last_face_info 
                for info in current_info:
                    box = info['box']
                    name = info['name']
                    color = info['color']
                    score = info['score']
                    
                    cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 2)
                    label = f"{name} ({score:.2f})"
                    cv2.putText(frame, label, (box[0], box[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # 计算 FPS
            fps_counter += 1
            if time.time() - fps_start_time > 2.0:
                current_fps = fps_counter / (time.time() - fps_start_time)
                # print(f"[Performance] Video FPS: {current_fps:.1f}")
                fps_counter = 0
                fps_start_time = time.time()
            
            # 显示 FPS
            cv2.putText(frame, f"FPS: {current_fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            # 更新输出帧
            output_frame = frame.copy()
        
        # 必须保留短暂休眠，否则读取视频文件时速度过快会占满 CPU 导致系统卡死
        time.sleep(0.01)

def _prune_unknown_identities(now_ts: float):
    """清理超时的未知身份，避免列表无限增长。"""
    global unknown_identities
    unknown_identities = [u for u in unknown_identities if (now_ts - u.get('last_seen', 0)) <= UNKNOWN_TTL_SECONDS]


def _add_unknown_embeddings(embeddings):
    """将本次检测到的 Unknown embeddings 合并进 unknown_identities，实现去重计数。

    去重策略：
    - 与已有 unknown_identities 逐个比对相似度
    - 相似度 >= UNKNOWN_DEDUP_SIM_THRESHOLD 视为同一未知人，只更新时间
    - 否则新增一条未知身份

    :return: 本次调用新增的“未知人数”（去重后）
    """
    global unknown_identities

    now_ts = time.time()
    _prune_unknown_identities(now_ts)

    if not embeddings:
        return 0

    added = 0
    for emb in embeddings:
        matched = False
        for u in unknown_identities:
            try:
                sim = engine.compute_sim(emb, u['embedding'])
            except Exception:
                sim = 0.0

            if sim >= UNKNOWN_DEDUP_SIM_THRESHOLD:
                u['last_seen'] = now_ts
                matched = True
                break

        if not matched:
            unknown_identities.append({"embedding": emb, "last_seen": now_ts})
            added += 1

    return added


def _get_unknown_count():
    now_ts = time.time()
    _prune_unknown_identities(now_ts)
    return len(unknown_identities)


def generate_frames():
    """视频流生成器"""
    global output_frame
    while True:
        if output_frame is None:
            time.sleep(0.1)
            continue
            
        # 将每一帧编码为JPEG
        ret, buffer = cv2.imencode('.jpg', output_frame)
        frame_bytes = buffer.tobytes()
        # 使用 multipart 格式传输视频流
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.028) # 控制传输帧率 (约 30 FPS)


@app.route('/')
def index():
    """主页"""
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    """视频流路由"""
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/person_face/<path:filename>')
def serve_face_image(filename):
    """提供人脸图片访问"""
    return send_from_directory('person_face', filename)


@app.route('/api/take_attendance', methods=['POST'])
def take_attendance():
    """处理点名请求 (实时摄像头/视频流)"""
    global known_embeddings, raw_frame, current_session_students

    t_all0 = time.perf_counter()

    # 0) grab frame
    t0 = time.perf_counter()
    frame = raw_frame.copy() if raw_frame is not None else None
    t_grab = time.perf_counter() - t0

    if frame is None:
        return jsonify({"status": "error", "message": "No frame available"}), 500

    # 1) inference
    t0 = time.perf_counter()
    detected_names, processed_img = engine.detect_and_recognize(frame, known_embeddings)
    t_infer = time.perf_counter() - t0

    # 2) Unknown 去重
    t0 = time.perf_counter()
    unknown_embeddings = engine.detect_unknown_embeddings(frame, known_embeddings)
    t_unk_embed = time.perf_counter() - t0

    t0 = time.perf_counter()
    with unknown_lock:
        unknown_added = _add_unknown_embeddings(unknown_embeddings)
        unknown_count = _get_unknown_count()
    t_unk_merge = time.perf_counter() - t0

    # 更新当前课程集合（名单内/已识别）
    for name in detected_names:
        if name != "Unknown":
            current_session_students.add(name)

    present_known_count = len(current_session_students)
    present_total_count = present_known_count + unknown_count

    # 3) write image
    t0 = time.perf_counter()
    cv2.imwrite(LAST_RESULT_PATH, processed_img)
    t_write_img = time.perf_counter() - t0

    # 4) DB writes
    t0 = time.perf_counter()
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    for name in detected_names:
        if name != "Unknown":
            db.log_attendance(name, "Present")
    t_db = time.perf_counter() - t0

    t_all = time.perf_counter() - t_all0
    if t_all > 1.0:
        print(
            f"[PERF] /api/take_attendance total={_ms(t_all)}ms grab={_ms(t_grab)}ms infer={_ms(t_infer)}ms "
            f"unk_embed={_ms(t_unk_embed)}ms unk_merge={_ms(t_unk_merge)}ms write_img={_ms(t_write_img)}ms db={_ms(t_db)}ms"
        )

    return jsonify({
        "status": "success",
        # count: 总到课（含未知）
        "count": present_total_count,
        # known_count: 名单内到课人数
        "known_count": present_known_count,
        # unknown_count: 去重后的未知人数
        "unknown_count": unknown_count,
        # unknown_in_this_call: 本次新增未知人数（去重后）
        "unknown_in_this_call": unknown_added,
        "names": list(current_session_students),
        "current_names": detected_names,
        "time": timestamp,
        "image_url": LAST_RESULT_PATH + f"?t={time.time()}",
        "perf_ms": {
            "total": _ms(t_all),
            "grab": _ms(t_grab),
            "infer": _ms(t_infer),
            "unknown_embed": _ms(t_unk_embed),
            "unknown_merge": _ms(t_unk_merge),
            "write_image": _ms(t_write_img),
            "db": _ms(t_db),
        },
    })


@app.route('/api/test_attendance', methods=['POST'])
def test_attendance():
    """处理点名请求 (测试图片)"""
    global known_embeddings, current_session_students

    t_all0 = time.perf_counter()

    test_image_path = os.path.join("classroom", "41.jpg")
    if not os.path.exists(test_image_path):
        return jsonify({"status": "error", "message": f"找不到测试图片: {test_image_path}"})

    # 1) inference
    t0 = time.perf_counter()
    detected_names, processed_img = engine.detect_and_recognize(test_image_path, known_embeddings)
    t_infer = time.perf_counter() - t0

    if processed_img is None:
        return jsonify({"status": "error", "message": "无法读取或处理测试图片"})

    # 2) Unknown 去重
    t0 = time.perf_counter()
    unknown_embeddings = engine.detect_unknown_embeddings(test_image_path, known_embeddings)
    t_unk_embed = time.perf_counter() - t0

    t0 = time.perf_counter()
    with unknown_lock:
        unknown_added = _add_unknown_embeddings(unknown_embeddings)
        unknown_count = _get_unknown_count()
    t_unk_merge = time.perf_counter() - t0

    # 更新当前课程集合（名单内/已识别）
    for name in detected_names:
        if name != "Unknown":
            current_session_students.add(name)

    present_known_count = len(current_session_students)
    present_total_count = present_known_count + unknown_count

    # 3) write image
    t0 = time.perf_counter()
    cv2.imwrite(LAST_RESULT_PATH, processed_img)
    t_write_img = time.perf_counter() - t0

    # 4) DB writes
    t0 = time.perf_counter()
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    for name in detected_names:
        if name != "Unknown":
            db.log_attendance(name, "Present")
    t_db = time.perf_counter() - t0

    t_all = time.perf_counter() - t_all0
    if t_all > 1.0:
        print(
            f"[PERF] /api/test_attendance total={_ms(t_all)}ms infer={_ms(t_infer)}ms "
            f"unk_embed={_ms(t_unk_embed)}ms unk_merge={_ms(t_unk_merge)}ms write_img={_ms(t_write_img)}ms db={_ms(t_db)}ms"
        )

    return jsonify({
        "status": "success",
        "count": present_total_count,
        "known_count": present_known_count,
        "unknown_count": unknown_count,
        "unknown_in_this_call": unknown_added,
        "names": list(current_session_students),
        "current_names": detected_names,
        "time": timestamp,
        "image_url": LAST_RESULT_PATH + f"?t={time.time()}",
        "perf_ms": {
            "total": _ms(t_all),
            "infer": _ms(t_infer),
            "unknown_embed": _ms(t_unk_embed),
            "unknown_merge": _ms(t_unk_merge),
            "write_image": _ms(t_write_img),
            "db": _ms(t_db),
        },
    })


@app.route('/api/toggle_inference', methods=['POST'])
def toggle_inference():
    """切换实时推理模式"""
    global is_inference_running
    is_inference_running = not is_inference_running
    return jsonify({"status": "success", "inference_running": is_inference_running})


@app.route('/api/reset_session', methods=['POST'])
def reset_session():
    """重置当前课程点名记录"""
    global current_session_students, unknown_identities
    current_session_students = set()
    with unknown_lock:
        unknown_identities = []
    return jsonify({"status": "success", "message": "Session reset"})


@app.route('/api/get_current_attendance', methods=['GET'])
def get_current_attendance():
    """获取当前课程的实时点名情况（实时推理只统计名单内到课）"""
    global current_session_students

    present_known_count = len(current_session_students)

    return jsonify({
        "status": "success",
        "count": present_known_count,
        "known_count": present_known_count,
        "unknown_count": 0,
        "names": list(current_session_students),
    })


@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
    """管理员登录"""
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        if username == 'admin' and password == 'admin':
            session['logged_in'] = True
            return redirect(url_for('admin_dashboard'))
        else:
            return render_template('login.html', error="Invalid credentials")
    return render_template('login.html')


@app.route('/admin/logout')
def admin_logout():
    """管理员登出"""
    session.pop('logged_in', None)
    return redirect(url_for('admin_login'))


@app.route('/admin/dashboard')
def admin_dashboard():
    """管理员仪表盘"""
    if not session.get('logged_in'):
        return redirect(url_for('admin_login'))

    students = db.get_all_students()
    # 修正路径分隔符以便在网页显示
    for s in students:
        if s['face_path']:
            s['face_path'] = s['face_path'].replace('\\', '/')

    attendance_logs = db.get_all_attendance()
    return render_template('admin.html', students=students, logs=attendance_logs)


@app.route('/admin/delete_student/<name>', methods=['POST'])
def delete_student(name):
    """删除学生"""
    global known_embeddings
    if not session.get('logged_in'):
        return jsonify({"status": "error", "message": "Unauthorized"}), 401

    if db.delete_student(name):
        # 更新内存缓存
        known_embeddings = db.get_all_embeddings()
        return jsonify({"status": "success"})
    else:
        return jsonify({"status": "error", "message": "Delete failed"})


@app.route('/admin/reload_model', methods=['POST'])
def reload_model():
    """重新加载模型和数据库"""
    global known_embeddings
    if not session.get('logged_in'):
        return jsonify({"status": "error", "message": "Unauthorized"}), 401

    known_embeddings = db.get_all_embeddings()
    return jsonify({"status": "success", "message": f"Reloaded {len(known_embeddings)} faces"})


@app.route('/admin/scan_faces', methods=['POST'])
def scan_faces():
    """扫描 person_face 目录下的新图片并注册"""
    global known_embeddings
    if not session.get('logged_in'):
        return jsonify({"status": "error", "message": "Unauthorized"}), 401

    face_dir = "person_face"
    if not os.path.exists(face_dir):
        return jsonify({"status": "error", "message": "Directory not found"}), 404

    # 强制重新扫描所有文件 (因为更换了模型，旧特征已失效)
    # 注意：这不会删除数据库中已有的条目，只会跳过已存在的名字。
    # 为了支持更换模型，我们需要一种方式更新特征。
    # 这里简单处理：如果请求中包含 force=true，则覆盖。
    force_update = request.args.get('force') == 'true'
    
    count = 0
    updated_count = 0
    
    for filename in os.listdir(face_dir):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            name = os.path.splitext(filename)[0]
            
            # 检查是否已存在
            if name in known_embeddings and not force_update:
                continue

            image_path = os.path.join(face_dir, filename)
            embedding = engine.get_embedding_from_file(image_path)

            if embedding is not None:
                # 默认 GPA
                gpa = 3.0
                
                if name in known_embeddings:
                    # 更新现有学生特征 (需要 database_manager 支持 update，这里假设 add_student 会处理或我们需要先删后加)
                    # 简单起见，先删除再添加
                    db.delete_student(name)
                    if db.add_student(name, image_path, embedding, gpa):
                        updated_count += 1
                else:
                    if db.add_student(name, image_path, embedding, gpa):
                        count += 1

    # 更新缓存
    known_embeddings = db.get_all_embeddings()

    return jsonify({"status": "success", "message": f"Registered {count} new, Updated {updated_count} existing students"})


@app.route('/api/generate_question', methods=['POST'])
def generate_question():
    """生成课堂提问"""
    data = request.json
    topic = data.get('topic', 'General Knowledge')

    try:
        completion = client.chat.completions.create(
            model="doubao-seed-1-6-251015",
            messages=[
                      {
                        "role": "system",
                        "content": f"你是一个经验丰富的{topic}研究生教授，能根据给定主题生成简短的测验问题和答案。"
                      },
                      {
                        "role": "user",
                        "content": f"生成一个关于以下主题的简短测验问题及其答案：{topic}。其难度评分为{random.randint(50, 200)},基准满分为100。严格遵守格式要求，不要注解和说明。格式：问题：[question] 答案：[answer] 难度：[score]"
                      }
                    ],
            temperature=0.7,
            extra_body={
                "thinking": {
                    "type": "disabled"  # 不使用深度思考能力，加快响应
                }
            }
        )
        content = completion.choices[0].message.content

        # 解析问题和答案
        question = content
        answer = "答案未找到"
        difficulty = "未知"

        # 尝试简单的解析
        if "答案：" in content:
            parts = content.split("答案：")
            question = parts[0].replace("问题：", "").strip()

            rest = parts[1].strip()
            if "难度：" in rest:
                ans_parts = rest.split("难度：")
                answer = ans_parts[0].strip()
                difficulty = ans_parts[1].strip()
            else:
                answer = rest

        elif "Answer:" in content:
             parts = content.split("Answer:")
             question = parts[0].replace("Question:", "").strip()
             answer = parts[1].strip()

        # 生成唯一ID并存储答案
        question_id = str(uuid.uuid4())
        QUESTION_STORE[question_id] = answer

        return jsonify({
            "status": "success",
            "question": question,
            "difficulty": difficulty,
            "id": question_id
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@app.route('/api/reveal_answer', methods=['POST'])
def reveal_answer():
    """获取问题答案"""
    data = request.json
    question_id = data.get('id')

    if question_id in QUESTION_STORE:
        answer = QUESTION_STORE.get(question_id)
        return jsonify({"status": "success", "answer": answer})
    else:
        return jsonify({"status": "error", "message": "Answer not found or expired"})


@app.route('/api/random_call', methods=['POST'])
def random_call():
    """
    加权随机点名
    公式: W = (Wbase * Cabsences) + (Wgrade * 1/Score_avg) + (Wtime * Tlast_called) + Random(0,1)
    """
    try:
        # 1. 获取所有学生及其统计数据
        students = db.get_all_students_with_stats()
        if not students:
            return jsonify({"status": "error", "message": "No students found"})

        # 2. 定义权重系数 (可根据需要调整)
        W_base = 2.0    # 缺勤权重
        W_grade = 5.0   # 成绩权重 (成绩越低越容易被点，因为是 1/Score)
        W_time = 0.5    # 时间权重 (越久没被点越容易被点)

        candidates = []
        current_time = datetime.now()

        for s in students:
            # --- 计算各项指标 ---
            
            # C_absences: 缺勤次数
            c_absences = s['absences']
            
            # Score_avg: 平均分 (防止除以0)
            score_avg = s['gpa'] if s['gpa'] > 0.1 else 0.1
            
            # T_last_called: 距离上次被点名的时间 (小时)
            t_last_called = 0
            if s['last_called_time']:
                try:
                    last_time = datetime.strptime(s['last_called_time'], "%Y-%m-%d %H:%M:%S")
                    delta = current_time - last_time
                    t_last_called = delta.total_seconds() / 3600.0 # 转换为小时
                except:
                    t_last_called = 24 * 7 # 如果解析失败，默认很久没点 (7天)
            else:
                t_last_called = 24 * 7 # 如果从未被点过，默认很久 (7天)

            # --- 计算权重 W ---
            # W = (Wbase * Cabsences) + (Wgrade * 1/Score_avg) + (Wtime * Tlast_called) + Random(0,1)
            random_val = random.random() # 0.0 - 1.0
            
            weight = (W_base * c_absences) + \
                     (W_grade * (1.0 / score_avg)) + \
                     (W_time * t_last_called) + \
                     random_val
            
            candidates.append({
                "name": s['name'],
                "weight": weight,
                "details": {
                    "absences": c_absences,
                    "gpa": s['gpa'],
                    "hours_since_last": round(t_last_called, 1),
                    "random_val": round(random_val, 2)
                }
            })

        # 3. 选择权重最大的学生
        # 按权重降序排序
        candidates.sort(key=lambda x: x['weight'], reverse=True)
        selected = candidates[0]
        
        # 4. 更新该学生的最后点名时间
        db.update_last_called(selected['name'])

        # 打印详细的计算过程到控制台
        print("\n" + "="*50)
        print(f"🎲 随机点名结果: {selected['name']}")
        print(f"📊 最终得分 (Weight): {selected['weight']:.4f}")
        print("-" * 30)
        print(f"  • 缺勤次数 (Absences): {selected['details']['absences']} (权重 {W_base})")
        print(f"  • 平均成绩 (GPA):      {selected['details']['gpa']} (权重 {W_grade})")
        print(f"  • 距上次点名 (Hours):  {selected['details']['hours_since_last']} (权重 {W_time})")
        print(f"  • 随机因子 (Random):   {selected['details']['random_val']}")
        print("-" * 30)
        print(f"📝 计算公式: W = ({W_base} * {selected['details']['absences']}) + ({W_grade} * 1/{selected['details']['gpa']}) + ({W_time} * {selected['details']['hours_since_last']}) + {selected['details']['random_val']}")
        print("="*50 + "\n")

        return jsonify({
            "status": "success",
            "selected_student": selected['name'],
            "score": round(selected['weight'], 2),
            "details": selected['details'],
            "formula": f"W = ({W_base} * {selected['details']['absences']}) + ({W_grade} * 1/{selected['details']['gpa']}) + ({W_time} * {selected['details']['hours_since_last']}) + {selected['details']['random_val']}"
        })

    except Exception as e:
        print(f"Random call error: {e}")
        return jsonify({"status": "error", "message": str(e)})


@app.route('/api/get_absent_students', methods=['GET'])
def get_absent_students():
    """获取缺勤名单"""
    global current_session_students

    try:
        # 获取所有注册学生
        all_students = db.get_all_students()
        all_names = set(s['name'] for s in all_students)

        # 计算缺勤名单（所有注册学生 - 当前已到(名单内)学生）
        absent_names = list(all_names - current_session_students)
        absent_names.sort()

        count = len(absent_names)

        # 打印到控制台 (限制前100个)
        print("\n" + "="*50)
        print(f"📉 缺勤名单统计 (总计: {count} 人)")
        print("-" * 30)
        
        limit = 100
        for i, name in enumerate(absent_names):
            if i >= limit:
                print(f"... 以及其他 {count - limit} 人")
                break
            print(f"  [{i+1}] {name}")
            
        print("="*50 + "\n")
        
        return jsonify({
            "status": "success",
            "count": count,
            "absent_names": absent_names,  # 返回完整名单给前端
            "limit_printed": limit
        })
    except Exception as e:
        print(f"Get absent students error: {e}")
        return jsonify({"status": "error", "message": str(e)})


def _ms(s: float) -> float:
    return round(s * 1000.0, 2)


# 确保在启动服务时完成一次初始化（测试环境可通过 SKIP_INIT_SYSTEM=1 跳过）
if os.environ.get("SKIP_INIT_SYSTEM") != "1":
    init_system()

if __name__ == '__main__':
    # 生产/开发运行时再初始化一遍（init_system 内部有幂等保护）
    init_system()
    # 启动 Web 服务 (host='0.0.0.0' 允许局域网访问)
    app.run(host='0.0.0.0', port=5000, debug=True)