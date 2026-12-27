# TASK.md

## 当前状态
- **v0.2.12 已正式发布**：已完成卡片正文通栏排版修复、版本号升级（`0.2.12`）与文档更新；已推送 GitHub（`v0.2.12`）、Docker Hub（`instarsea/trendsonar:v0.2.12` & `latest`）并完成 fnOS NAS 双演示容器（`ainews.izam.cn` / `mednews.izam.cn`）更新与实测验真。

## 本轮主要变更（v0.2.12）
1. **卡片正文通栏排版修复**：
   - 移除 `static/css/components.css` 中 `.summary-box` 的 `max-width: 82ch`，修复首页与报告页新闻卡片摘要仅占左侧约六成、右侧大面积留白的问题。
   - 同步移除 `static/css/pages/topics.css`（`.hint` 的 `58ch`、`.topic-summary` 的 `84ch`）及 `static/css/pages/topic-detail.css`（`.topic-record-card` 的 `74ch`）中同类偏窄行宽限制，并经 Playwright 渲染确认卡片正文与卡片内容区等宽通栏显示（`1114px / 1114px`）。
2. **版本升级与文档更新**：
   - 将 `app/core/config.py` 中 `VERSION` 与 `AI_USER_AGENT` 升级至 `0.2.12`，同步更新 `README.md` 与 `README.en-US.md` 版本号及更新日志。

## v0.2.11 已发布变更
1. **CSS 分层重构与去重**：
   - 新增 `static/css/tokens.css` 与 `static/css/components.css`，重写 `static/css/base.css` 及全部 6 个页面 CSS，清除跨文件复制与多轮补丁覆盖，统一 `1200px` 容器宽度与 `480/640/768/1024px` 四个响应式断点。
2. **深色模式修复与图表实时联动**：
   - 清除全部硬编码浅色背景与低对比度文字，迁移至语义 Token。
   - `static/js/base.js` 切换主题时派发 `ts:themechange` 事件；`ui-common.js` 提供 `getChartTheme()` / `onThemeChange()`；报告页、专题详情页、词项分析弹窗及图谱页均支持深浅色实时重绘。
3. **全局非阻塞反馈与可访问性**：
   - `ui-common.js` 新增 `showToast` / `showConfirm` / `showPrompt`，全站 32 处原生 `alert / confirm / prompt` 已全部替换（残留 0 处）。
   - 统一 `MultiSelect` 组件并增强 ARIA / `Esc` 关闭与弹窗焦点回退；强化 `:focus-visible` 焦点环。
4. **核心页面体验升级**：
   - **首页**：对齐分类 Tab 与工具条，新增激活筛选 Chips 与已加载计数；卡片摘要操作区独立规整；AI 助手升级为右侧抽屉，支持加宽视图、遮罩关闭与新对话重置。
   - **图谱**：提升浅/深色默认连线可见度、消除边标签与节点文字重叠；新增画布缩放控件与右侧未选态高频枢纽词入口。
   - **专题 & 专题详情**：专题桌面工具条内置地区多选并移除冗余桌面抽屉；专题详情页接入新闻详情与词项分析弹窗，时间轴改为默认前 6 条 + 自然滚动展开。
   - **报告**：新增吸顶页内目录、可折叠长篇 AI 综述、Top 10 水平来源柱状图、配置弹窗接入 `MultiSelect`、开放移动端历史报告抽屉入口。
   - **管理后台**：登录页改为居中窄卡片；采用单行工作台顶栏（标题 + 页签 + 状态 + 退出）取消外层卡片嵌套；配置页重构为「左侧粘性分组侧栏 + 右侧单栏聚焦表单」（含跨组实时搜索、配置键名展示、密码显示/隐藏切换、保存重启重连倒计时）；拆出 `static/js/pages/admin-logs.js` 承载彩色终端日志（级别胶囊、正倒序阅读）及每 5 秒轮询后台任务的 `#adminTaskAlert` 错误告警条（支持一键前往修复配置与手动重试）。
5. **定时调度报错防死循环修复**：
   - `app/services/task_manager.py` 补全 `error_type` 状态字段；`app/services/pipeline_service.py` 新增 `_get_config_fingerprint()` 与 `_wait_for_error_recovery()`。
   - 定时全流程发生报错（含 Embedding/LLM Key 无效、服务不可用、数据库异常等）时仅提示一次报错并暂停执行，每 5 秒静默检测配置变更（自动重载配置与 `ai_service`）、数据库恢复或手动触发后自动恢复，彻底消除反复抓取与日志刷屏；补充 2 项异步单测至 `tests/test_retry_policies.py`。
6. **新版轻量化高精度爬虫架构重构（移除 Crawl4AI 与 litellm）**：
   - 新增 `app/services/article_extractor.py`：实现 `JSON-LD / Next.js SSR JSON -> Trafilatura -> BS4 语义兜底` 三级正文抽取 + 质量闸门 + AI 列表兜底 DOM 瘦身（`compact_html_for_ai_extraction`）。
   - 新增 `app/services/browser_pool.py`：实现进程内懒启动、空闲 120s 自动回收的单一复用 `PlaywrightBrowserPool`（拦截图片/字体/样式、单次加载内快慢双阶段提取）与 `DomainStrategyCache` 域名级路由缓存。
   - 重构 `app/services/crawler_service.py` 与 `app/services/topic_service.py`：静态正文改用 `curl_cffi` 模拟真实 Chrome TLS 指纹直取；RSS/API 列表复用连接池并支持 `ETag / Last-Modified` 304 跳过；删除全部 `Crawl4AI` 与 `litellm` 依赖，新增 6 项专项测试（`tests/test_crawler_upgrade.py`）。

## 待办事项
- 本地启动服务后，可按需在浏览器中实测浅/深色模式与移动端细节并更新 `docs/images/` 截图。
- 如需发布新版本，按 `AGENTS.md` 规范更新版本号、`README.md` 更新日志、构建推送 Docker 镜像并推送 Git。
