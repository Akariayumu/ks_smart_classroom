import cv2
import os
from ultralytics import YOLO

def main():
    # 配置路径
    input_dir = "test"
    output_dir = "person_face"

    # 检查输入目录
    if not os.path.exists(input_dir):
        print(f"错误: 找不到输入目录: {input_dir}")
        return

    # 检查输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"已创建输出目录: {output_dir}")

    # 初始化 YOLOv8 模型
    print("正在初始化 YOLOv8 模型...")
    try:
        # 使用 yolov8n-face.pt (如果专门做人脸检测) 或者 yolov8n.pt (通用检测，class 0 是人)
        # 这里我们使用通用的 yolov8n.pt 并只筛选 'person' 类别
        # 如果你有专门的人脸检测模型，请替换模型路径
        model = YOLO("yolov8n.pt")
    except Exception as e:
        print(f"模型加载失败: {e}")
        return

    # 获取所有图片文件
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    image_files = [f for f in os.listdir(input_dir) if os.path.splitext(f)[1].lower() in image_extensions]

    if not image_files:
        print(f"在 '{input_dir}' 目录下未找到任何图片文件。")
        return

    print(f"找到 {len(image_files)} 张图片，开始批量处理...")

    global_count = 0

    for filename in image_files:
        input_image_path = os.path.join(input_dir, filename)

        # 读取图片
        img = cv2.imread(input_image_path)
        if img is None:
            print(f"错误: 图片读取失败 {filename}，跳过。")
            continue

        # 检测人脸 (这里检测的是 'person')
        results = model(img, verbose=False)

        # 提取检测框
        boxes = []
        for result in results:
            for box in result.boxes:
                # 类别 ID 0 通常是 'person' 在 COCO 数据集中
                if int(box.cls) == 0:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = box.conf[0].item()
                    boxes.append((int(x1), int(y1), int(x2), int(y2), conf))

        if not boxes:
            print(f"{filename}: 未检测到任何人(person)。")
            continue

        # 按照从左到右排序
        boxes.sort(key=lambda x: x[0])

        # 分割并保存
        for i, (x1, y1, x2, y2, conf) in enumerate(boxes):
            # 边界检查
            h, w, _ = img.shape
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            # 裁剪
            person_img = img[y1:y2, x1:x2]

            if person_img.size == 0:
                continue

            global_count += 1
            # 保存文件名 p1.jpg, p2.jpg ... (全局计数)
            save_name = f"p{global_count}.jpg"
            save_path = os.path.join(output_dir, save_name)

            cv2.imwrite(save_path, person_img)
            print(f"已保存: {save_path} (来自: {filename}, 尺寸: {person_img.shape[1]}x{person_img.shape[0]}, 置信度: {conf:.2f})")

    print(f"\n处理完成！共保存 {global_count} 张图片到 '{output_dir}' 目录。")
    print("现在您可以运行 'init_db_script.py' 来将这些学生注册到数据库中。")

if __name__ == "__main__":
    main()
