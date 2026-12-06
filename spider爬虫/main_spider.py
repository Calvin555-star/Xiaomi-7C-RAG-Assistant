import DrissionPage
from DrissionPage.common import By
import time
import json
import random
import re


# ================= 1. 搜索并获取笔记 URL 模块 =================

def get_search_urls(page, keyword, max_scroll=3):
    """
    搜索关键词并滚动页面，获取多个帖子的 URL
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
                  '//*[@id="mfContainer"]/div/div[1]/div/div/div[1]/div/div[2]')).click()
        # 输入关键词
        page.ele((By.XPATH,
                  '//*[@id="mfContainer"]/div/div[1]/div/div/div[1]/div/div[2]')).input(
            keyword)
        time.sleep(1.5)
        # 点击搜索
        page.ele((By.XPATH,
                  '//*[@id="mfContainer"]/div/div[1]/div/div/div[1]/div/div[3]/button[2]')).click()

        # 等待页面加载出来
        text_button = page.wait.eles_loaded(
            (By.XPATH, "//button[text()='综合']"))

        if text_button:
            time.sleep(1)
            print(
                f"⏳ 搜索成功，准备滚动 {max_scroll} 次加载更多帖子...")

            for scroll_count in range(max_scroll):
                # 执行滚动页面的js代码
                page.run_js("window.scrollBy(0,1100)")
                time.sleep(1)

                # 接收1次数据包
                packet = page.listen.wait(count=1,
                                          timeout=5)
                if packet:
                    print(
                        f'  ✅ 成功捕获第 {scroll_count + 1} 页数据包！')
                    try:
                        data_list = \
                        packet.response.body['data'][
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
                else:
                    print(
                        "  ⚠️ 未监听到新数据包，可能到底部了。")
                    break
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

if __name__ == '__main__':
    KEYWORD = '小米7c扫地机器人评价'
    MAX_SCROLL = 3
    OUTPUT_FILE = '../data/xhs_batch_data.json'

    # 1. 初始化主窗口（就当做搜索页专用）
    search_page = DrissionPage.ChromiumPage()

    # 2. 启动监听并获取 URL 列表
    search_page.listen.start("api/sns/web/v2/search/notes")
    url_list = get_search_urls(search_page, KEYWORD,
                               max_scroll=MAX_SCROLL)

    # 获取完毕，停止监听，释放资源
    search_page.listen.stop()

    if not url_list:
        print("没有获取到任何 URL，程序结束。")
        search_page.close()
        exit()

    all_notes_data = []

    # ================= 核心改动 =================
    # 3. 开辟一个新标签页，专门用来跳转详情页！
    print("\n🚀 成功获取 URL 列表，正在开启新的工作标签页...")
    detail_page = search_page.new_tab()
    # ============================================

    # 4. 在【新标签页】里循环抓取
    for i, url in enumerate(url_list):
        print(
            f"\n========== 正在抓取第 {i + 1}/{len(url_list)} 个帖子 ==========")

        # 传给 get_note_data 的是 detail_page（新标签页），不是 search_page
        comments = get_note_data(detail_page, url)

        if comments:
            all_notes_data.extend(comments)

        # 阶段性保存
        if (i + 1) % 5 == 0 or (i + 1) == len(url_list):
            with open(OUTPUT_FILE, 'w',
                      encoding='utf-8') as f:
                json.dump(all_notes_data, f,
                          ensure_ascii=False, indent=4)
            print(
                f"  💾 阶段性保存：已保存 {len(all_notes_data)} 条数据到 {OUTPUT_FILE}")

        time.sleep(random.uniform(3, 5))

    print(
        f"\n🎉 批量抓取结束！总计抓取了 {len(all_notes_data)} 条数据，已保存至 {OUTPUT_FILE}")

    # 抓完了，把两个标签页都关掉
    detail_page.close()
    search_page.close()