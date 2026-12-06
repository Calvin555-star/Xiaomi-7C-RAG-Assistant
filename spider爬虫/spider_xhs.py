# 导包
from DrissionPage import ChromiumPage
from DrissionPage.common import By
import time

# def get_url(input_but, page):
#     # 接收note_id, xsec_token, url的列表
#     note_id_li = xsec_token_li = url_li = []
#     if input_but:
#         # 点击搜索框
#         page.ele((By.XPATH, '//*[@id="mfContainer"]/div/div[1]/div/div/div[1]/div/div[2]')).click()
#         # 输入搜索关键词——小米7c扫地机器人评价
#         page.ele((By.XPATH, '//*[@id="mfContainer"]/div/div[1]/div/div/div[1]/div/div[2]')).input('小米7c扫地机器人评价')
#         time.sleep(1.5)
#         # 点击搜索
#         page.ele((By.XPATH,'//*[@id="mfContainer"]/div/div[1]/div/div/div[1]/div/div[3]/button[2]')).click()
#         # 等待页面加载出来
#         text_button = page.wait.eles_loaded((By.XPATH, "//button[text()='综合']"))
#         if text_button:
#             # 保险期间，再多等待1秒
#             time.sleep(1)
#             # 下滑页面
#             js_code = "window.scrollBy(0,1100)"
#             while True:
#                 # 执行滚动页面的js代码
#                 page.run_js(js_code)
#                 # 接收count次数据包
#                 is_api_list = page.listen.wait(count=1,timeout=10)
#                 print(f'布尔值：{is_api_list}')
#                 if is_api_list:
#                     for item in is_api_list:
#                         data_list = item.response.body['data']['items']
#                         print(data_list)
#                         for data in data_list:
#                             note_id = data['id'] if 'id' in data else '无'
#                             xsec_token = data['xsec_token'] if 'xsec_token' in data else '无'
#                             model_type = data['model_type'] if 'model_type' in data else '无'
#                             if model_type == 'hot_query':
#                                 continue
#                             # 根据网页结构，model_type标签筛选掉打广告的帖子
#                             elif model_type == 'note':
#                                 detail_url = f'https://www.xiaohongshu.com/explore/{note_id}?xsec_token={xsec_token}&xsec_source=pc_feed'
#                                 # print(f"笔记 ID: {note_id}, Xsec Token: {xsec_token}, 详情页url: {detail_url}")
#                                 note_id_li.append(note_id)
#                                 xsec_token_li.append(xsec_token)
#                                 url_li.append(detail_url)
#
#     print(f'个数{len(note_id_li) | len(xsec_token_li) | len(url_li)}', note_id_li, xsec_token_li, url_li, sep='\n')
def get_url(input_but, page):
    note_id_li = []
    xsec_token_li = []
    url_li = []

    if input_but:
        # 输入和点击逻辑
        page.ele((By.XPATH,'//*[@id="mfContainer"]/div/div[1]/div/div/div[1]/div/div[2]')).click()
        page.ele((By.XPATH,'//*[@id="mfContainer"]/div/div[1]/div/div/div[1]/div/div[2]')).input('小米7c扫地机器人评价')
        time.sleep(1.5)
        page.ele((By.XPATH,'//*[@id="mfContainer"]/div/div[1]/div/div/div[1]/div/div[3]/button[2]')).click()

        text_button = page.wait.eles_loaded((By.XPATH, "//button[text()='综合']"))
        if text_button:
            time.sleep(1)
            # js_code = "window.scrollBy(0,1100)"
            # 控制翻页次数，比如最多滚动 5 次（按需修改）
            # max_scroll = 5
            # for scroll_count in range(max_scroll):
            #     print(f"正在第 {scroll_count + 1} 次下滑加载...")
            #     page.run_js(js_code)

            # 监听 1 个数据包，最多等 5 秒（如果没有新数据，说明到底了）
            packet = page.listen.wait(count=1,timeout=5)

            if packet:
                print('成功捕获一页数据包！')
                try:
                    # 注意：这里直接使用 packet，不需要 for 循环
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

                            # 避免重复抓取同一个帖子
                            if note_id not in note_id_li:
                                note_id_li.append(
                                    note_id)
                                xsec_token_li.append(
                                    xsec_token)
                                url_li.append(
                                    detail_url)
                except Exception as e:
                    print(f"解析数据时出错: {e}")
            else:
                # packet 为 False，说明没有监听到新包，大概率是到底了或者被风控了
                print("未捕获到新数据包，可能已经滑到底部，终止滚动。")

    print(f'个数{len(note_id_li) | len(xsec_token_li) | len(url_li)}', note_id_li, xsec_token_li, url_li, sep='\n')
    # 这里可以选择 return 回去，或者直接存本地
    return note_id_li, url_li

if __name__ == '__main__':
    # 初始化浏览器对象
    page = ChromiumPage()
    # 设置监听，获取详情页的note_id和xsec_token
    page.listen.start("api/sns/web/v2/search/notes")
    # 访问小红书主页
    page.get('https://www.xiaohongshu.com/explore')
    # 判断搜索框是否加载出来，获取布尔值
    input_but = page.wait.eles_loaded((By.XPATH,'//div[@class="textarea-wrapper"]'))
    get_url(input_but, page)

    time.sleep(2)
    page.close()