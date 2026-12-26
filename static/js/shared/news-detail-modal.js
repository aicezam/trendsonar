// 本文件提供全站复用的新闻详情弹窗控制器，统一处理 XSS 安全渲染、相似报道竞态保护与摘要生成联动。
(function (global) {
    "use strict";

    /**
     * 输入: 弹窗 DOM ID 与回调配置 `{ onOpenTerm, onSummaryGenerated, otherModalId, allowGenerateSummary }`
     * 输出: 新闻详情弹窗控制器 `{ open, close, isOpen, generateSummary }`
     * 作用: 消除首页、报告页、图谱页重复的新闻详情弹窗代码，并修复弹窗内重新生成摘要后内容不刷新以及快速切卡时的竞态串台问题。
     */
    function createNewsDetailModal(config) {
        const UI = global.TrendSonarUI;
        const opts = config || {};
        const modal = document.getElementById(opts.modalId || "newsDetailModal");
        const closeBtn = document.getElementById(opts.closeBtnId || "detailCloseBtn");
        const titleEl = document.getElementById(opts.titleId || "detailTitle");
        const bodyEl = document.getElementById(opts.bodyId || "detailBody");
        const otherModalId = opts.otherModalId || "termAnalysisModal";
        const allowGenerateSummary = opts.allowGenerateSummary !== false;

        let detailSeq = 0;
        let detailAbort = null;
        let similarAbort = null;
        let currentNewsId = 0;
        let lastFocusedEl = null;

        function isOpen() {
            return Boolean(modal && modal.classList.contains("show"));
        }

        function abortRequests() {
            if (detailAbort) {
                detailAbort.abort();
                detailAbort = null;
            }
            if (similarAbort) {
                similarAbort.abort();
                similarAbort = null;
            }
        }

        function close() {
            detailSeq += 1;
            abortRequests();
            currentNewsId = 0;
            if (!modal) return;
            modal.classList.remove("show");
            modal.classList.remove("stacked");
            modal.setAttribute("aria-hidden", "true");
            const otherModal = otherModalId ? document.getElementById(otherModalId) : null;
            if (!otherModal || !otherModal.classList.contains("show")) {
                document.body.classList.remove("modal-open");
            }
            if (lastFocusedEl && typeof lastFocusedEl.focus === "function") {
                try { lastFocusedEl.focus(); } catch (e) {}
            }
            lastFocusedEl = null;
        }

        function renderTags(items, emptyText) {
            const values = (items || []).filter(function (x) { return typeof x === "string" && x.trim(); }).slice(0, 16);
            if (!values.length) return '<div class="detail-empty">' + UI.escapeHtml(emptyText) + "</div>";
            return values.map(function (x) {
                const escaped = UI.escapeHtml(x);
                if (typeof opts.onOpenTerm === "function") {
                    return '<button type="button" class="detail-chip detail-chip-btn" data-detail-term="' + escaped + '">' + escaped + "</button>";
                }
                return '<span class="detail-chip">' + escaped + "</span>";
            }).join("");
        }

        function renderNewsList(items, emptyText) {
            if (!items || !items.length) return '<div class="detail-empty">' + UI.escapeHtml(emptyText) + "</div>";
            return items.map(function (item) {
                const time = item.time ? new Date(item.time).toLocaleString("zh-CN") : "-";
                const itemId = Number(item.id || 0);
                const safeUrl = UI.safeExternalUrl(item.url);
                const titleHtml = itemId > 0
                    ? '<button class="detail-inline-link" type="button" data-detail-open-id="' + itemId + '">' + UI.escapeHtml(item.title || "(无标题)") + "</button>"
                    : (safeUrl
                        ? '<a href="' + UI.escapeHtml(safeUrl) + '" target="_blank" rel="noopener noreferrer">' + UI.escapeHtml(item.title || "(无标题)") + "</a>"
                        : "<span>" + UI.escapeHtml(item.title || "(无标题)") + "</span>");
                return '<div class="detail-list-item">' +
                    titleHtml +
                    '<div class="detail-item-meta">' +
                        "<span>" + UI.escapeHtml(item.source || "未知来源") + "</span>" +
                        "<span>" + UI.escapeHtml(time) + "</span>" +
                        "<span>热度 " + Number(item.heat || 0).toFixed(1) + "</span>" +
                    "</div>" +
                "</div>";
            }).join("");
        }

        function renderRelatedSources(items) {
            if (!items || !items.length) return '<div class="detail-empty">暂无关联报道</div>';
            return items.map(function (item, idx) {
                const safeUrl = UI.safeExternalUrl(item.url);
                const linkHtml = safeUrl
                    ? '<a href="' + UI.escapeHtml(safeUrl) + '" target="_blank" rel="noopener noreferrer">' + UI.escapeHtml(item.title || item.url || "查看原文") + "</a>"
                    : "<span>" + UI.escapeHtml(item.title || "暂无有效链接") + "</span>";
                return '<div class="detail-source-row">' +
                    '<div class="detail-source-index">' + (idx + 1) + "</div>" +
                    '<div class="detail-source-main">' +
                        '<div class="detail-source-name">' + UI.escapeHtml(item.name || "未知来源") + "</div>" +
                        linkHtml +
                    "</div>" +
                "</div>";
            }).join("");
        }

        function renderRelatedTopics(items) {
            if (!items || !items.length) return '<div class="detail-empty">暂未关联专题</div>';
            return items.map(function (item) {
                const topicId = Number(item.id || 0);
                const updated = item.updated_time ? new Date(item.updated_time).toLocaleString("zh-CN") : "-";
                const snippet = item.matched_timeline && item.matched_timeline.content
                    ? '<div class="detail-topic-snippet">' + UI.escapeHtml(item.matched_timeline.content) + "</div>"
                    : "";
                return '<a class="detail-topic-link" href="/topics/' + topicId + '">' +
                    '<div class="detail-topic-name">' + UI.escapeHtml(item.name || "未命名专题") + "</div>" +
                    '<div class="detail-topic-meta">热度 ' + Number(item.heat_score || 0).toFixed(1) + " · " + UI.escapeHtml(updated) + "</div>" +
                    snippet +
                "</a>";
            }).join("");
        }

        function renderDetail(data) {
            if (!bodyEl || !titleEl) return;
            const news = data.news || {};
            const status = data.content_status || {};
            const time = news.time ? new Date(news.time).toLocaleString("zh-CN") : "-";
            const newsUrl = UI.safeExternalUrl(news.url);
            const sourceLabel = UI.escapeHtml(news.source || "未知来源");
            const sourceHtml = newsUrl
                ? '<a class="detail-source-link" href="' + UI.escapeHtml(newsUrl) + '" target="_blank" rel="noopener noreferrer">' + sourceLabel + "</a>"
                : "<span>" + sourceLabel + "</span>";
            const titleLabel = UI.escapeHtml(news.title || "新闻详情");
            titleEl.innerHTML = newsUrl
                ? '<a class="news-detail-title-link" href="' + UI.escapeHtml(newsUrl) + '" target="_blank" rel="noopener noreferrer">' + titleLabel + "</a>"
                : titleLabel;

            const summaryHtml = news.summary
                ? UI.renderSafeMarkdown(news.summary)
                : '<div class="detail-empty">暂无摘要，可点击右侧按钮生成摘要。</div>';

            const regenBtnHtml = allowGenerateSummary && news.id
                ? '<button class="btn-link" type="button" data-detail-gen-summary="' + Number(news.id) + '">' + (news.summary ? "重新生成" : "生成摘要") + "</button>"
                : "";

            const topicSection = (data.topics && data.topics.length)
                ? '<div class="detail-section"><div class="detail-section-title">相关专题</div><div class="detail-topic-list">' + renderRelatedTopics(data.topics) + "</div></div>"
                : "";

            const sourceSection = (data.related_sources && data.related_sources.length)
                ? '<div class="detail-section"><div class="detail-section-title">关联报道来源</div><div class="detail-source-list">' + renderRelatedSources(data.related_sources) + "</div></div>"
                : "";

            bodyEl.innerHTML =
                '<div class="detail-meta-line">' +
                    sourceHtml +
                    "<span>" + UI.escapeHtml(time) + "</span>" +
                    '<span class="meta-heat-val">热度 ' + Number(news.heat || 0).toFixed(1) + "</span>" +
                    '<span class="meta-sent-val ' + UI.sentimentClass(news.sentiment_label) + '">' +
                        UI.escapeHtml(news.sentiment_label || "未分析") +
                        (news.sentiment_score !== undefined && news.sentiment_score !== null ? "：" + UI.escapeHtml(news.sentiment_score) : "") +
                    "</span>" +
                "</div>" +
                '<div class="detail-status-grid">' +
                    '<div><strong id="detailSummaryStatus">' + (status.has_summary ? "已有摘要" : "暂无摘要") + "</strong><span>新闻摘要</span></div>" +
                    "<div><strong>" + Number(status.related_source_count || 0) + "</strong><span>关联报道</span></div>" +
                "</div>" +
                '<div class="detail-section">' +
                    '<div class="detail-section-title"><span>新闻摘要</span>' + regenBtnHtml + "</div>" +
                    '<div class="detail-summary markdown-body" data-news-id="' + Number(news.id || 0) + '">' + summaryHtml + "</div>" +
                "</div>" +
                '<div class="detail-two-col">' +
                    '<div class="detail-section"><div class="detail-section-title">关键词</div><div class="detail-chip-row">' + renderTags(news.keywords, "暂无关键词") + "</div></div>" +
                    '<div class="detail-section"><div class="detail-section-title">实体</div><div class="detail-chip-row">' + renderTags(news.entities, "暂无实体") + "</div></div>" +
                "</div>" +
                topicSection +
                '<div class="detail-section" id="similarNewsSection">' +
                    '<div class="detail-section-title">可能相似的报道</div>' +
                    '<div id="similarNewsList" class="detail-list"><div class="detail-empty">查询中……</div></div>' +
                "</div>" +
                sourceSection;
        }

        async function loadSimilar(id, seq) {
            const listEl = document.getElementById("similarNewsList");
            if (!listEl) return;
            similarAbort = new AbortController();
            try {
                const resp = await fetch("/api/news/" + id + "/similar", {
                    method: "GET",
                    cache: "no-store",
                    signal: similarAbort.signal
                });
                if (!resp.ok) throw new Error("HTTP " + resp.status);
                const data = await resp.json();
                if (seq !== detailSeq || !isOpen()) return;
                const items = data.data || [];
                listEl.innerHTML = items.length
                    ? renderNewsList(items, "暂无相似报道")
                    : '<div class="detail-empty">暂无相似报道</div>';
            } catch (e) {
                if (e && e.name === "AbortError") return;
                if (seq !== detailSeq || !isOpen()) return;
                listEl.innerHTML = '<div class="detail-empty">相似报道加载失败：' + UI.escapeHtml((e && e.message) || "未知错误") + "</div>";
            } finally {
                if (seq === detailSeq) similarAbort = null;
            }
        }

        async function generateSummary(newsId, triggerBtn) {
            const id = Number(newsId || 0);
            if (!id) return;
            return UI.withBusyButton(triggerBtn, async function () {
                const modalSummary = bodyEl ? bodyEl.querySelector('.detail-summary[data-news-id="' + id + '"]') : null;
                const prevHtml = modalSummary ? modalSummary.innerHTML : "";
                if (modalSummary) {
                    modalSummary.innerHTML = '<div class="detail-loading">正在生成摘要...</div>';
                }
                try {
                    const resp = await fetch("/api/generate_summary/" + id, { method: "POST" });
                    const data = await resp.json().catch(function () { return {}; });
                    if (!resp.ok) {
                        throw new Error(data.detail || ("HTTP " + resp.status));
                    }
                    if (!data.summary) {
                        throw new Error("未获取到有效摘要");
                    }
                    if (modalSummary && currentNewsId === id) {
                        modalSummary.innerHTML = UI.renderSafeMarkdown(data.summary);
                        const statusEl = document.getElementById("detailSummaryStatus");
                        if (statusEl) statusEl.textContent = "已有摘要";
                    }
                    if (typeof opts.onSummaryGenerated === "function") {
                        opts.onSummaryGenerated(id, data.summary);
                    }
                    UI.showToast("摘要已更新", "success");
                } catch (err) {
                    if (modalSummary && currentNewsId === id) {
                        modalSummary.innerHTML = prevHtml;
                    }
                    UI.showToast("摘要生成失败：" + ((err && err.message) || "请稍后重试"), "error");
                }
            }, "生成中...");
        }

        async function open(id, openOpts) {
            const newsId = Number(id || 0);
            if (!newsId || !modal || !bodyEl || !titleEl) return;
            const o = openOpts || {};
            abortRequests();
            const seq = ++detailSeq;
            currentNewsId = newsId;

            const otherModal = otherModalId ? document.getElementById(otherModalId) : null;
            const stacked = Boolean(o.replace && otherModal && otherModal.classList.contains("show"));

            if (!isOpen()) lastFocusedEl = document.activeElement;
            titleEl.textContent = "新闻详情";
            bodyEl.innerHTML = '<div class="detail-loading">加载中...</div>';
            modal.classList.add("show");
            modal.classList.toggle("stacked", stacked);
            modal.setAttribute("aria-hidden", "false");
            document.body.classList.add("modal-open");
            if (closeBtn) closeBtn.focus();

            detailAbort = new AbortController();
            try {
                const resp = await fetch("/api/news/" + newsId, {
                    method: "GET",
                    cache: "no-store",
                    signal: detailAbort.signal
                });
                if (!resp.ok) throw new Error("HTTP " + resp.status);
                const data = await resp.json();
                if (seq !== detailSeq || !isOpen()) return;
                renderDetail(data);
                loadSimilar(newsId, seq);
            } catch (e) {
                if (e && e.name === "AbortError") return;
                if (seq !== detailSeq || !isOpen()) return;
                bodyEl.innerHTML = '<div class="detail-empty">加载失败：' + UI.escapeHtml((e && e.message) || "未知错误") + "</div>";
            } finally {
                if (seq === detailSeq) detailAbort = null;
            }
        }

        if (closeBtn) closeBtn.addEventListener("click", close);
        if (modal) {
            modal.addEventListener("click", function (e) {
                if (e.target === modal) close();
            });
        }
        if (bodyEl) {
            bodyEl.addEventListener("click", function (e) {
                const termBtn = e.target.closest("[data-detail-term]");
                if (termBtn && typeof opts.onOpenTerm === "function") {
                    opts.onOpenTerm(termBtn.dataset.detailTerm || termBtn.textContent);
                    return;
                }
                const openBtn = e.target.closest("[data-detail-open-id]");
                if (openBtn) {
                    const nextId = Number(openBtn.dataset.detailOpenId || 0);
                    if (nextId > 0) open(nextId, { replace: true });
                    return;
                }
                const genBtn = e.target.closest("[data-detail-gen-summary]");
                if (genBtn) {
                    generateSummary(Number(genBtn.dataset.detailGenSummary || 0), genBtn);
                }
            });
        }

        global.addEventListener("pagehide", abortRequests);

        return {
            open: open,
            close: close,
            isOpen: isOpen,
            generateSummary: generateSummary
        };
    }

    global.TrendSonarNewsModal = {
        create: createNewsDetailModal
    };
})(window);
