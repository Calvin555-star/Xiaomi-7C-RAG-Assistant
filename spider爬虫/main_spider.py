import DrissionPage
from DrissionPage.common import By
import time
import json
import random
import re
import os


# ================= 1. 搜索并获取笔记 URL 模块 =================

def get_search_urls(page, keyword, target_urls=60,
                    max_scrolls=40, scroll_pixels=1100):
    """
    搜索关键词并按需滚动，直到帖子数达到 target_urls 或没有更多数据
    注意：此函数执行完毕后，page 依然停留在搜索页
    """
    print(f"🔍 正在搜索关键词：{keyword} ...")
    url_li = []
    note_id_li = []

    # 访问主页并等待搜索框加载（原封不动）
    page.get('https://www.xiaohongshu.com/explore')
    input_but = page.wait.eles_loaded(
        (By.XPATH, '//div[@class="textarea-wrapper"]'))
    time.sleep(2)

    if not input_but:
        print("❌ 搜索框未加载出来，请检查网络或登录状态。")
        return []

    try:
        # 点击搜索框
        page.ele((By.XPATH,
                  '//*[@id="mfContainer"]/div/div[1]/div/div/div[1]/div[1]')).click()
        # 输入关键词
        page.ele((By.XPATH,
                  '//*[@id="mfContainer"]/div/div[1]/div/div/div[1]/div[1]')).input(
            keyword)
        time.sleep(1.5)
        # 点击搜索
        page.ele((By.XPATH,
                  '//*[@id="mfContainer"]/div/div[1]/div/div/div[1]/div[2]/div[2]/div/div/div')).click()

        # 等待结果页加载（小红书已把"综合"改为"笔记"标签）
        # normalize-space 兼容文本前后空格
        text_button = page.wait.eles_loaded(
            (By.XPATH, "//div[text()=' 笔记 ']"))

        if text_button:
            time.sleep(1)
            print(
                f"⏳ 搜索成功，目标 {target_urls} 个帖子，按需滚动加载...")

            # 鼠标悬停在"筛选"按钮上（不要点击），自动弹出筛选项面板，再点"最多评论"
            try:
                filter_btn = page.ele(
                    (By.XPATH, '//span[text()="筛选"]'), timeout=3)
                if filter_btn:
                    page.actions.move_to(filter_btn)
                    time.sleep(0.8)
                    sort_item = page.ele(
                        (By.XPATH, '//*[@id="global"]/div[2]/div[2]/div/div[3]/div/div[1]/div/div/div[1]/div[1]/div/div[8]/span'),
                        timeout=5)
                    if not sort_item:
                        sort_item = page.ele(
                            (By.XPATH, '//span[normalize-space(text())="最多评论"]'),
                            timeout=3)
                    if sort_item:
                        # 清空搜索初始包，确保接下来收到的是排序后的数据包
                        page.listen.clear()
                        sort_item.click()
                        print("  🔀 已按「最多评论」排序")
                        time.sleep(1.5)
                    else:
                        print("  ⚠️ 未找到「最多评论」筛选项，使用默认排序")
                else:
                    print("  ⚠️ 未找到「筛选」按钮，使用默认排序")
            except Exception as e:
                print(f"  ⚠️ 设置排序失败，使用默认排序：{e}")

            stale_rounds = 0
            scroll_count = 0

            # 先收搜索后必定到达的第一个数据包，再判断是否需要滚动
            while len(url_li) < target_urls and scroll_count <= max_scrolls:
                packet = page.listen.wait(count=1, timeout=8)
                if not packet:
                    print("  ⚠️ 未监听到新数据包，可能到底部了。")
                    break

                before = len(url_li)
                try:
                    data_list = packet.response.body['data'][
                        'items']
                    for data in data_list:
                        model_type = data.get(
                            'model_type', '')
                        if model_type == 'hot_query':
                            continue
                        elif model_type == 'note':
                            note_id = data.get('id',
                                               '无')
                            xsec_token = data.get(
                                'xsec_token', '无')
                            detail_url = f'https://www.xiaohongshu.com/explore/{note_id}?xsec_token={xsec_token}&xsec_source=pc_feed'

                            if note_id not in note_id_li:
                                note_id_li.append(
                                    note_id)
                                url_li.append(
                                    detail_url)
                except Exception as e:
                    print(f"  解析数据时出错: {e}")

                new_count = len(url_li) - before
                print(
                    f"  ✅ 第 {scroll_count + 1} 个数据包：新增 {new_count} 帖，"
                    f"累计 {len(url_li)}/{target_urls}")

                # 帖子数已达目标，不再滚动，交给下一个关键词
                if len(url_li) >= target_urls:
                    break

                # 连续两个数据包都没有新帖，判定没有更多内容
                if new_count == 0:
                    stale_rounds += 1
                    if stale_rounds >= 2:
                        print("  ⚠️ 连续没有新帖，停止滚动。")
                        break
                else:
                    stale_rounds = 0

                # 抓完这个数据包之后再往下滚，进入下一轮
                page.run_js(
                    f"window.scrollBy(0,{scroll_pixels})")
                scroll_count += 1
                time.sleep(random.uniform(0.8, 1.5))
    except Exception as e:
        print(f"❌ 搜索模块出错: {e}")

    print(f"✅ 共获取到 {len(url_li)} 个不重复的笔记 URL。")
    return url_li


# ================= 2. 详情页抓取模块 =================

def clean_text(text):
    if not text:
        return ""
    text = re.sub(r'回复\s+.*?\s*:', '', text)
    return text.strip()


def get_note_data(detail_page, url):
    """
    注意：这里传入的是【新的标签页对象】 detail_page，不是搜索页的 page
    """
    print(f"\n正在处理: {url}")
    try:
        detail_page.get(url)
        detail_page.wait.eles_loaded(
            'xpath://div[contains(@class, "comment-item")]',
            timeout=10)
        time.sleep(2)

        title_ele = detail_page.ele(
            'xpath://h1[@id="detail-title"]', timeout=1)
        title = title_ele.text if title_ele else "无标题"
        desc_ele = detail_page.ele(
            'xpath://div[@class="desc"]/span/span[1]',
            timeout=1)
        desc = desc_ele.text if desc_ele else "无简介"
        print(f"  👉 标题: {title}")

        # 深度展开二级评论
        print("  ⏳ 开始滚动并尝试动态展开所有二级评论...")
        for _ in range(3):
            detail_page.run_js("window.scrollBy(0, 1500)")
            time.sleep(1)

        click_rounds = 0
        while True:
            expand_buttons = detail_page.eles(
                'xpath://div[contains(@class, "show-more")]')
            valid_buttons = [btn for btn in expand_buttons
                             if "展开" in btn.text]

            if not valid_buttons:
                print(
                    f"  ✅ 所有回复已完全展开（共点击了 {click_rounds} 轮）。")
                break

            print(
                f"  👉 第 {click_rounds + 1} 轮展开，发现 {len(valid_buttons)} 个待点击按钮...")
            for btn in valid_buttons:
                try:
                    btn.scroll.to_see()
                    time.sleep(0.1)
                    btn.click()
                    time.sleep(random.uniform(0.4, 0.6))
                except Exception:
                    pass

            click_rounds += 1
            if click_rounds > 50:
                print("  ⚠️ 达到 50 轮上限，强制停止。")
                break
            detail_page.run_js("window.scrollBy(0, 800)")
            time.sleep(1)

        # 解析数据
        print("  ⏳ 开始解析数据...")
        all_comments = []
        parent_comments = detail_page.eles(
            'xpath://div[contains(@class, "parent-comment")]',
            timeout=2)

        for p_idx, p_comment in enumerate(parent_comments):
            main_item = p_comment.ele(
                'xpath:.//div[contains(@class, "comment-item") and not(contains(@class, "comment-item-sub"))]',
                timeout=0.2)
            if not main_item:
                continue

            parent_id = main_item.attr('id').replace(
                'comment-', '') if main_item.attr(
                'id') else f"p_{p_idx}"

            author_ele = main_item.ele('css:.name',
                                       timeout=0.2)
            author = author_ele.text if author_ele else "未知用户"

            content_ele = main_item.ele(
                'css:.content .note-text', timeout=0.2)
            content = clean_text(
                content_ele.text) if content_ele else ""

            if not content: continue

            all_comments.append({
                "note_title": title,
                "note_desc": desc,
                "comment_id": parent_id,
                "parent_id": None,
                "level": 1,
                "author": author,
                "content": content
            })

            sub_items = p_comment.eles(
                'css:.comment-item-sub', timeout=0.2)
            for sub_item in sub_items:
                sub_id = sub_item.attr('id').replace(
                    'comment-', '') if sub_item.attr(
                    'id') else "unknown"
                sub_author_ele = sub_item.ele('css:.name',
                                              timeout=0.2)
                sub_author = sub_author_ele.text if sub_author_ele else "未知用户"
                sub_content_ele = sub_item.ele(
                    'css:.content .note-text', timeout=0.2)
                sub_content = clean_text(
                    sub_content_ele.text) if sub_content_ele else ""

                if sub_content:
                    all_comments.append({
                        "note_title": title,
                        "note_desc": desc,
                        "comment_id": sub_id,
                        "parent_id": parent_id,
                        "level": 2,
                        "author": sub_author,
                        "content": sub_content
                    })

        print(
            f"  ✅ 解析完毕，提取了 {len(all_comments)} 条有效评论。")
        return all_comments

    except Exception as e:
        print(f"❌ 抓取详情页出错: {e}")
        return []


# ================= 3. 主流程 =================

# 每个型号的目标评论条数
TARGET_PER_MODEL = 1000
# 每次下滑的像素（固定），滚动次数不固定，由数据量决定
SCROLL_PIXELS = 1100
# 每组关键词希望拿到的帖子数，够了就停止滚动
TARGET_URLS_PER_KEYWORD = 60
# 搜索滚动的安全上限，防止异常情况下死循环
MAX_SCROLLS_PER_KEYWORD = 40
OUTPUT_FILE = '../data/xhs_batch_data.json'

# 要抓取的品牌与型号；想换型号直接改这里
# 也可以给某个任务加 "keywords": [...] 覆盖默认的三组关键词
# 2,3跑不够
MODELS = [
    # {"brand": "科沃斯", "model": "X9 Pro"},
    # {"brand": "科沃斯", "model": "T80"},         # 评论数量太少，放弃
    # {"brand": "石头", "model": "G30"},
    # {"brand": "石头", "model": "P20 Ultra"},
    # {"brand": "云鲸", "model": "J6"},         # 评论数量太少，放弃
    # {"brand": "云鲸", "model": "J5"},
    # {"brand": "追觅", "model": "X50 Ultra"},    # 评论数量太少，放弃
    # {"brand": "追觅", "model": "S40"},
    # {"brand": "小米", "model": "7C"},
    # {"brand": "小米", "model": "M30S"},
]


def build_keywords(task):
    """没指定 keywords 时，按品牌型号自动生成三组关键词"""
    if task.get("keywords"):
        return task["keywords"]
    name = f"{task['brand']}{task['model']}"
    return [
        f"{name} 扫地机 评价",
        f"{name} 扫地机 真实使用感受",
        f"{name} 扫地机 缺点 避雷",
    ]


def dedupe_key(item):
    """一条评论的唯一键，用于跨关键词、跨批次去重"""
    return (item.get("note_title"), item.get("comment_id"),
            item.get("parent_id"), item.get("content"))


def load_existing(path):
    """读取已有数据，支持中断后继续抓取"""
    if not os.path.exists(path):
        return []
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception as e:
        print(f"⚠️ 读取已有数据失败，将从头开始：{e}")
        return []


def save_all(data, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


if __name__ == '__main__':
    # 1. 初始化主窗口（搜索页专用）
    search_page = DrissionPage.ChromiumPage()
    detail_page = None

    # 2. 载入已有数据并建立去重集合（追加写，不再覆盖）
    all_notes_data = load_existing(OUTPUT_FILE)
    seen_keys = {dedupe_key(x) for x in all_notes_data}
    print(f"📦 已有数据 {len(all_notes_data)} 条，本次在其基础上追加去重。")

    # 3. 逐个型号抓取
    for model_idx, task in enumerate(MODELS, 1):
        model_name = f"{task['brand']}{task['model']}"
        print(f"\n{'=' * 20} 型号 {model_idx}/{len(MODELS)}：{model_name} {'=' * 20}")

        added_this_model = 0
        tried_urls = set()
        note_count = 0

        # 依次尝试该型号的多组关键词，凑够目标条数就停
        for keyword in build_keywords(task):
            if added_this_model >= TARGET_PER_MODEL:
                break

            print(f"\n🔍 [{model_name}] 搜索关键词：{keyword}")
            search_page.listen.start("api/sns/web/v2/search/notes")
            try:
                url_list = get_search_urls(
                    search_page, keyword,
                    target_urls=TARGET_URLS_PER_KEYWORD,
                    max_scrolls=MAX_SCROLLS_PER_KEYWORD,
                    scroll_pixels=SCROLL_PIXELS)
            finally:
                search_page.listen.stop()

            if not url_list:
                print(f"  ⚠️ 关键词「{keyword}」没有搜到笔记，换下一个关键词。")
                continue

            if detail_page is None:
                print("\n🚀 正在开启详情页工作标签页...")
                detail_page = search_page.new_tab()

            for url in url_list:
                if added_this_model >= TARGET_PER_MODEL:
                    break
                if url in tried_urls:
                    continue
                tried_urls.add(url)

                comments = get_note_data(detail_page, url)
                note_count += 1

                new_comments = []
                for item in comments:
                    key = dedupe_key(item)
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    new_comments.append(item)

                all_notes_data.extend(new_comments)
                added_this_model += len(new_comments)

                print(f"  📈 {model_name} 进度：{added_this_model}/{TARGET_PER_MODEL}"
                      f"（已处理 {note_count} 篇笔记）")

                # 每 5 篇笔记保存一次，中断也不丢数据
                if note_count % 5 == 0:
                    save_all(all_notes_data, OUTPUT_FILE)
                    print(f"  💾 阶段性保存：累计 {len(all_notes_data)} 条 → {OUTPUT_FILE}")

                time.sleep(random.uniform(3, 5))

        save_all(all_notes_data, OUTPUT_FILE)
        if added_this_model < TARGET_PER_MODEL:
            print(f"⚠️ {model_name} 仅新增 {added_this_model} 条，未达到目标 {TARGET_PER_MODEL}。")
        print(f"✅ {model_name} 完成：本次新增 {added_this_model} 条，累计 {len(all_notes_data)} 条。")

    print(f"\n🎉 全部型号抓取结束！总计 {len(all_notes_data)} 条数据，已保存至 {OUTPUT_FILE}")

    # 抓完了，把两个标签页都关掉
    if detail_page is not None:
        detail_page.close()
    search_page.close()