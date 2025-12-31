import os
import time
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

# 参议院议员列表页 URL (已更新为重定向后的实际地址)
# 原地址 /current/giin.htm 是一个 JS 跳转页面，直接访问目标页面 /219/giin.htm
LIST_URL = "https://www.sangiin.go.jp/japanese/joho1/kousei/giin/219/giin.htm"

# 保存照片的文件夹名称
OUTPUT_DIR = "sangiin_member_photos"


def clean_name(text):
    """
    清洗名字：
    1. 移除 '（读音）' 部分
    2. 移除 '[旧姓]' 部分
    3. 移除空格和换行符
    """
    if not text:
        return "unknown"

    # 如果详情页标题包含读音，如 "青島　健太（あおしま　けんた）"，只取括号前的部分
    if '（' in text:
        text = text.split('（')[0]

    # 移除可能存在的方括号别名
    if '[' in text:
        text = text.split('[')[0]

    # 移除全角/半角空格、换行以及可能非法的文件名字符
    cleaned = text.replace("　", "").replace(" ", "").replace("\n", "").replace("\r", "")
    return cleaned.strip()


def download_image(img_url, file_path):
    try:
        # 下载图片时也带上Headers
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Referer': LIST_URL
        }
        img_data = requests.get(img_url, headers=headers, timeout=15).content
        with open(file_path, 'wb') as f:
            f.write(img_data)
        return True
    except Exception as e:
        print(f"Error downloading image: {e}")
        return False


def main():
    # 创建保存目录
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created directory: {OUTPUT_DIR}")

    print(f"Starting crawler on: {LIST_URL}")

    try:
        # 1. 请求列表页 - 增强 Header 伪装
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8',
            'Accept-Language': 'ja,en-US;q=0.9,en;q=0.8',
            'Cache-Control': 'max-age=0',
            'Connection': 'keep-alive'
        }
        response = requests.get(LIST_URL, headers=headers, timeout=15)

        # 检查状态码
        if response.status_code != 200:
            print(f"Failed to fetch page. Status code: {response.status_code}")
            return

        # 强制使用 utf-8 编码 (根据页面 meta 标签)
        response.encoding = 'utf-8'
        soup = BeautifulSoup(response.text, 'html.parser')

        # 调试：打印页面标题，确认是否访问到了正确的页面
        page_title = soup.title.text.strip() if soup.title else "No Title Found"
        print(f"Page Title: {page_title}")

    except Exception as e:
        print(f"Failed to fetch list page: {e}")
        return

    # 2. 提取所有议员的详情页链接
    links = soup.find_all('a', href=True)
    print(f"Total links found on page: {len(links)}")

    # 诊断：如果链接数极少，说明可能被拦截或页面为空，打印部分内容供检查
    if len(links) < 10:
        print("\n[WARNING] Found very few links. Possible blocking or parsing error.")
        print("--- Page Content Preview (First 500 chars) ---")
        print(soup.prettify()[:500])
        print("----------------------------------------------\n")

    profile_links = []
    seen_urls = set()

    for link in links:
        href = link.get('href')

        # 优化后的过滤逻辑
        if "profile/" in href and href.endswith(".htm") and "index.htm" not in href:
            full_url = urljoin(LIST_URL, href)
            if full_url not in seen_urls:
                profile_links.append(full_url)
                seen_urls.add(full_url)

    print(f"Found {len(profile_links)} profiles. Starting download...")

    count = 0
    for profile_url in profile_links:
        try:
            # 3. 请求详情页
            p_response = requests.get(profile_url, headers=headers, timeout=15)
            p_response.encoding = 'utf-8'  # 同样强制 utf-8
            p_soup = BeautifulSoup(p_response.text, 'html.parser')

            # 4. 提取名字
            name_tag = p_soup.find('h1', class_='profile-name')
            if not name_tag:
                # 备用方案：尝试从 title 提取
                if p_soup.title:
                    raw_name = p_soup.title.text.split('：')[0]
                else:
                    print(f"Skipping {profile_url}: Name not found")
                    continue
            else:
                raw_name = name_tag.text

            name = clean_name(raw_name)

            # 5. 提取照片 URL
            photo_div = p_soup.find('div', id='profile-photo')
            if photo_div:
                img_tag = photo_div.find('img')
                if img_tag:
                    img_src = img_tag.get('src')
                    img_url = urljoin(profile_url, img_src)

                    # 6. 下载并保存
                    filename = f"{name}.jpg"
                    file_path = os.path.join(OUTPUT_DIR, filename)

                    print(f"Downloading: {name} ...")
                    if download_image(img_url, file_path):
                        count += 1
                    else:
                        print(f"Failed to save image for: {name}")
                else:
                    print(f"No image tag found for: {name}")
            else:
                print(f"No photo container found for: {name}")

            time.sleep(0.3)  # 礼貌爬取

        except Exception as e:
            print(f"Error processing profile {profile_url}: {e}")

    print(f"\nDone! Successfully downloaded {count} photos.")


if __name__ == "__main__":
    main()