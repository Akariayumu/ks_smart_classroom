import requests
from bs4 import BeautifulSoup
import os
import time


def scrape_shugiin_members():
    # 创建保存图片的文件夹
    save_dir = "shugiin_members_photos"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    base_url = "https://www.shugiin.go.jp/internet/itdb_giinprof.nsf/html/profile/"

    # 模拟浏览器Header，防止被简单的反爬虫拦截
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }

    print(f"开始爬取，图片将保存在 {save_dir} 文件夹中...")

    # 循环遍历 001 到 465
    for i in range(1, 466):
        member_id = f"{i:03}"  # 将数字格式化为 001, 002...

        # 构造个人资料页面 URL 和 图片 URL
        profile_url = f"{base_url}{member_id}.html"
        # 注意：这里严格按照你提供的格式构造图片链接
        image_url = f"{base_url}{member_id}.jpg/$File/{member_id}.jpg"

        try:
            # 1. 请求个人资料页面以获取姓名
            resp = requests.get(profile_url, headers=headers, timeout=10)

            # 如果页面不存在（比如议员辞职导致ID空缺），跳过
            if resp.status_code != 200:
                print(f"[跳过] ID: {member_id} - 页面不存在 (Status: {resp.status_code})")
                continue

            # 关键：设置正确的编码，原网页是 Shift_JIS
            resp.encoding = 'shift_jis'

            # 解析 HTML
            soup = BeautifulSoup(resp.text, 'html.parser')

            # 提取包含名字的 h2 标签
            # <h2 id="TopContents"><span class="gicho">衆議院議長</span> 額賀　福志郎（ぬかが　ふくしろう）</h2>
            h2_tag = soup.find('h2', id='TopContents')

            if not h2_tag:
                print(f"[错误] ID: {member_id} - 无法解析姓名标签")
                continue

            # 移除 span 标签（例如“众议院议长”等头衔）
            for span in h2_tag.find_all('span'):
                span.decompose()

            # 获取文本并处理
            raw_text = h2_tag.get_text()

            # 1. 以全角括号 '（' 分割，去除读音部分
            name_text = raw_text.split('（')[0]
            # 2. 去除全角空格和半角空格
            clean_name = name_text.replace('　', '').replace(' ', '').strip()

            if not clean_name:
                clean_name = f"unknown_{member_id}"

            # 2. 下载图片
            img_resp = requests.get(image_url, headers=headers, timeout=10)

            if img_resp.status_code == 200:
                file_path = os.path.join(save_dir, f"{clean_name}.jpg")
                with open(file_path, 'wb') as f:
                    f.write(img_resp.content)
                print(f"[成功] ID: {member_id} -> {clean_name}.jpg")
            else:
                print(f"[失败] ID: {member_id} - 图片无法下载 ({clean_name})")

            # 礼貌性延时，避免对服务器造成过大压力
            time.sleep(0.5)

        except Exception as e:
            print(f"[异常] ID: {member_id}: {e}")

    print("爬取完成！")


if __name__ == "__main__":
    scrape_shugiin_members()