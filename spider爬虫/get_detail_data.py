import DrissionPage
from DrissionPage.common import By
import time
import json
import random
import re

detail_url_list = [
    'https://www.xiaohongshu.com/explore/6af2eb1d000000001803886a?xsec_token=AB_XcOM4a2j0yZkW3-lOKrf2Vd1-jWGQrHwpQcZbxWfss=&xsec_source=pc_feed',
    'https://www.xiaohongshu.com/explore/6ad4e17400000000290195bb?xsec_token=ABfbgBHYUqnoM644IMViXpMsAZ3ZNNXFB5i8_rig3j8ZQ=&xsec_source=pc_feed'
]


def clean_text(text):
    """清洗文本，去掉 '回复 xxx :' 这种冗余前缀和表情"""
    if not text:
        return ""
    text = re.sub(r'回复\s+.*?\s*:', '', text)
    return text.strip()


def get_note_data(page, url):
    print(f"\n正在处理: {url}")
    page.get(url)

    # 1. 等待页面评论加载出来
    page.wait.eles_loaded(
        'xpath://div[contains(@class, "comment-item")]',
        timeout=10)
    time.sleep(2)

    # 提取标题和简介 (同样加上超时限制，防卡死)
    title_ele = page.ele('xpath://h1[@id="detail-title"]',
                         timeout=1)
    title = title_ele.text if title_ele else "无标题"
    desc_ele = page.ele(
        'xpath://div[@class="desc"]/span/span[1]',
        timeout=1)
    desc = desc_ele.text if desc_ele else "无简介"
    print(f"  👉 标题: {title}")

    # ================= 以下是你原来的 while True 展开逻辑 =================
    print("  ⏳ 开始滚动并尝试动态展开所有二级评论...")
    for _ in range(3):
        page.run_js("window.scrollBy(0, 1500)")
        time.sleep(1)

    click_rounds = 0
    while True:
        expand_buttons = page.eles(
            'xpath://div[contains(@class, "show-more")]')
        valid_buttons = [btn for btn in expand_buttons if
                         "展开" in btn.text]

        if not valid_buttons:
            print(
                f"  ✅ 所有回复已完全展开（共点击了 {click_rounds} 轮）。")
            break

        print(
            f"  👉 第 {click_rounds + 1} 轮展开，发现 {len(valid_buttons)} 个待点击按钮...")
        for btn in valid_buttons:
            try:
                btn.scroll.to_see()
                time.sleep(0.1)  # 稍微缩短一点
                btn.click()
                time.sleep(random.uniform(0.4, 0.6))
            except Exception:
                pass

        click_rounds += 1
        if click_rounds > 50:
            break
        page.run_js("window.scrollBy(0, 800)")
        time.sleep(1)
    # =====================================================================

    # 2. 解析 DOM 提取评论（★★★ 核心优化在这里 ★★★）
    print("  ⏳ 开始解析数据（提速版）...")
    all_comments = []
    parent_comments = page.eles(
        'xpath://div[contains(@class, "parent-comment")]',
        timeout=2)

    for p_idx, p_comment in enumerate(parent_comments):
        # 加上 timeout=0.2，找不到元素就立即返回 None，绝不傻等！
        main_item = p_comment.ele(
            'xpath:.//div[contains(@class, "comment-item") and not(contains(@class, "comment-item-sub"))]',
            timeout=0.2)
        if not main_item:
            continue

        parent_id = main_item.attr('id').replace('comment-',
                                                 '') if main_item.attr(
            'id') else f"p_{p_idx}"

        # 改用更快的 class 查找，并且加上 timeout
        author_ele = main_item.ele('css:.name', timeout=0.2)
        author = author_ele.text if author_ele else "未知用户"

        content_ele = main_item.ele(
            'css:.content .note-text', timeout=0.2)
        content = clean_text(
            content_ele.text) if content_ele else ""

        # 只要内容为空，直接跳过，节省后续时间
        if not content:
            continue

        all_comments.append({
            "note_title": title,
            "note_desc": desc,
            "comment_id": parent_id,
            "parent_id": None,
            "level": 1,
            "author": author,
            "content": content
        })

        # 提取二级评论
        sub_items = p_comment.eles('css:.comment-item-sub',
                                   timeout=0.2)
        for sub_item in sub_items:
            sub_id = sub_item.attr('id').replace('comment-',
                                                 '') if sub_item.attr(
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
        f"  ✅ 解析完毕，共提取 {len(all_comments)} 条评论（含回复）")
    return all_comments


if __name__ == '__main__':
    page = DrissionPage.ChromiumPage()
    all_notes_data = []

    for i, url in enumerate(detail_url_list):
        print(
            f"\n========== 正在抓取第 {i + 1}/{len(detail_url_list)} 个链接 ==========")
        comments = get_note_data(page, url)

        if comments:
            all_notes_data.extend(comments)

        time.sleep(random.uniform(3, 5))

    with open('../data/xhs_comments_final.json', 'w',
              encoding='utf-8') as f:
        json.dump(all_notes_data, f, ensure_ascii=False,
                  indent=4)

    print(
        f"\n🎉 测试结束！总计抓取了 {len(all_notes_data)} 条数据，已保存至 xhs_comments_final.json")
    page.close()