// 本文件承载专题详情页的时间轴、趋势和图表交互逻辑。
const UI = window.TrendSonarUI;
const topicDetailPageDataEl = document.getElementById("page-data");
const topicDetailPageData = topicDetailPageDataEl ? JSON.parse(topicDetailPageDataEl.textContent || "{}") : {};
    const TOPIC_ID = Number(topicDetailPageData.topicId || 0);
    let currentSort = "desc"; // 默认倒序，最新节点在前
    let detailAbortController = null;
    let detailRequestSeq = 0;
    let topicAnalysisSignature = "";
    let chartSource = null;
    let chartSentiment = null;
    let chartCorrelation = null;
    let chartFreqTrend = null;
    let chartSentimentTrend = null;
    let chartTrendHeat = null;
    let chartTrendSentiment = null;
    let chartTrendSource = null;
    let chartTrendKeyword = null;
    let topicTrendLoaded = false;
    let currentTimeline = [];
    let timelineExpanded = false;
    let topicNegativeTerms = [];
    let topicPositiveTerms = [];
    let lastTrendData = null;
    let lastAnalysisCharts = null;
    const TIMELINE_PREVIEW_LIMIT = 6;
    const TS_CHART_COLORS = UI.TS_CHART_COLORS;
    const TS_HEAT_COLOR = "#ef4444";

    const termModal = window.TrendSonarTermModal.create({
        modalId: "termAnalysisModal",
        closeBtnId: "termAnalysisCloseBtn",
        titleId: "termAnalysisTitle",
        bodyId: "termAnalysisBody",
        otherModalId: "newsDetailModal",
        onOpenNewsDetail: (id, opts) => newsModal.open(id, opts)
    });

    const newsModal = window.TrendSonarNewsModal.create({
        modalId: "newsDetailModal",
        closeBtnId: "detailCloseBtn",
        titleId: "detailTitle",
        bodyId: "detailBody",
        otherModalId: "termAnalysisModal",
        onOpenTerm: (term) => termModal.open(term)
    });

    function getTooltipStyle(theme) {
        return {
            backgroundColor: theme.tooltipBg,
            borderColor: theme.tooltipBorder,
            borderWidth: 1,
            textStyle: { color: theme.textColor }
        };
    }

    function fmtTime(iso) {
        if (!iso) return "-";
        const d = new Date(iso);
        if (isNaN(d.getTime())) return iso;
        return d.toLocaleString();
    }

    function normalizeTermName(value) {
        return String(value || "").trim();
    }

    function getTermTone(word, negativeTerms = topicNegativeTerms, positiveTerms = topicPositiveTerms) {
        const name = normalizeTermName(typeof word === "string" ? word : word?.name);
        if ((negativeTerms || []).includes(name)) return "negative";
        if ((positiveTerms || []).includes(name)) return "positive";
        return UI.getTermTone(word);
    }

    function styleCooccurrenceNodes(nodes) {
        return UI.styleCooccurrenceNodes((nodes || []).map((node) => ({
            ...node,
            sentiment: getTermTone(node)
        })));
    }

    function el(tag, attrs = {}, children = []) {
        const node = document.createElement(tag);
        for (const [k, v] of Object.entries(attrs)) {
            if (k === "class") node.className = v;
            else if (k === "text") node.textContent = v;
            else if (k === "html") node.innerHTML = v;
            else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.substring(2).toLowerCase(), v);
            else node.setAttribute(k, v);
        }
        for (const c of children) node.appendChild(c);
        return node;
    }
    
    function toggleSort() {
        currentSort = (currentSort === "asc") ? "desc" : "asc";
        timelineExpanded = false;
        loadDetail();
    }

    function expandTimeline() {
        timelineExpanded = true;
        renderTimeline(currentTimeline);
    }

    function toggleSourceGroup(header) {
        const list = header.nextElementSibling;
        const icon = header.querySelector(".toggle-icon");
        if (list.classList.contains("hidden")) {
            list.classList.remove("hidden");
            icon.style.transform = "rotate(180deg)";
        } else {
            list.classList.add("hidden");
            icon.style.transform = "rotate(0deg)";
        }
    }
    
    async function regenerateOverview() {
        const ok = await UI.showConfirm({
            title: "重新生成专题综述",
            message: "确定要重新生成专题综述吗？这可能需要几十秒钟。",
            confirmText: "开始生成"
        });
        if (!ok) return;
        const btn = document.getElementById("regenBtn");
        return UI.withBusyButton(btn, async () => {
            try {
                const resp = await fetch(`/api/topics/${TOPIC_ID}/regenerate_overview`, { method: "POST" });
                if (resp.ok) {
                    await loadDetail();
                    UI.showToast("专题综述已重新生成", "success");
                } else {
                    const errData = await resp.json().catch(() => ({}));
                    UI.showToast("生成失败：" + (errData.detail || ("HTTP " + resp.status)), "error");
                }
            } catch (e) {
                UI.showToast("请求出错：" + e.message, "error");
            }
        }, "生成中...");
    }

    function setTimelineRefreshStatus(itemEl, text, tone = "") {
        if (!itemEl) return;
        let statusEl = itemEl.querySelector(".tl-refresh-status");
        if (!statusEl) {
            statusEl = el("div", { class: "tl-refresh-status" });
            const contentEl = itemEl.querySelector(".tl-content");
            if (contentEl) itemEl.insertBefore(statusEl, contentEl);
            else itemEl.appendChild(statusEl);
        }
        statusEl.textContent = text || "";
        statusEl.className = `tl-refresh-status${tone ? " " + tone : ""}`;
        statusEl.style.display = text ? "block" : "none";
        if (tone === "ok") {
            window.setTimeout(() => {
                statusEl.style.display = "none";
            }, 2200);
        }
    }

    async function readTimelineRefreshError(resp) {
        try {
            const data = await resp.json();
            return data.detail || data.message || "刷新失败";
        } catch (e) {
            return "刷新失败";
        }
    }

    async function refreshTimelineItem(itemId, btn) {
        const itemEl = btn ? btn.closest(".tl-item") : null;
        if (!itemId) {
            setTimelineRefreshStatus(itemEl, "这个节点缺少 ID，无法刷新。", "error");
            return;
        }
        if (btn.disabled) return;
        const originalTitle = btn.title;
        btn.disabled = true;
        btn.classList.add("loading");
        btn.title = "正在刷新摘要...";
        setTimelineRefreshStatus(itemEl, "正在刷新摘要，可能需要几十秒...", "loading");
        try {
            const resp = await fetch(`/api/topics/${TOPIC_ID}/timeline/${itemId}/refresh_summary`, { method: "POST" });
            if (!resp.ok) throw new Error(await readTimelineRefreshError(resp));
            const data = await resp.json();
            const updated = data.item || {};
            const target = currentTimeline.find(item => Number(item.id) === Number(itemId));
            if (target) {
                target.content = updated.content || target.content;
                target.time = updated.time || target.time;
                target.sources = updated.sources || target.sources;
            }
            const contentEl = itemEl ? itemEl.querySelector(".tl-content") : null;
            if (contentEl) contentEl.textContent = updated.content || "";
            setTimelineRefreshStatus(itemEl, "摘要已刷新。", "ok");
        } catch (e) {
            setTimelineRefreshStatus(itemEl, `刷新失败：${e.message}`, "error");
        } finally {
            btn.disabled = false;
            btn.classList.remove("loading");
            btn.title = originalTitle || "刷新节点摘要";
        }
    }

    function renderTimelineItem(it) {
        const item = el("div", { class: "tl-item" });
        const itemHead = el("div", { class: "tl-item-head" });
        itemHead.appendChild(el("div", { class: "tl-time", text: fmtTime(it.time) }));
        const refreshBtn = el("button", {
            class: "tl-refresh-btn",
            type: "button",
            title: "刷新节点摘要",
            "aria-label": "刷新节点摘要",
            onClick: (e) => {
                e.stopPropagation();
                refreshTimelineItem(it.id, e.currentTarget);
            }
        });
        refreshBtn.innerHTML = `<span aria-hidden="true">↻</span>`;
        itemHead.appendChild(refreshBtn);
        item.appendChild(itemHead);
        item.appendChild(el("div", { class: "tl-content", text: it.content || "" }));

        if (it.sources && it.sources.length > 0) {
            const sourcesContainer = el("div", { class: "tl-source" });
            sourcesContainer.appendChild(document.createTextNode("来源: "));

            it.sources.forEach((source, index) => {
                if (index > 0) sourcesContainer.appendChild(document.createTextNode(", "));
                const safeUrl = UI.safeExternalUrl(source.url);
                const label = source.name || source.title || "来源";
                if (safeUrl) {
                    sourcesContainer.appendChild(el("a", {
                        href: safeUrl,
                        target: "_blank",
                        rel: "noopener noreferrer",
                        text: label
                    }));
                } else {
                    sourcesContainer.appendChild(el("span", { text: label }));
                }
            });
            item.appendChild(sourcesContainer);
        } else if (it.source_url) {
            const safeUrl = UI.safeExternalUrl(it.source_url);
            const node = safeUrl
                ? el("a", { href: safeUrl, target: "_blank", rel: "noopener noreferrer", text: (it.source_name || "来源") })
                : el("span", { text: (it.source_name || "来源") });
            item.appendChild(el("div", { class: "tl-source" }, [node]));
        }

        return item;
    }

    function renderTimeline(timeline) {
        const timelineEl = document.getElementById("timeline");
        timelineEl.innerHTML = "";
        timelineEl.scrollTop = 0;
        if (!timeline.length) {
            timelineEl.appendChild(el("div", { class: "text", text: "暂无时间轴条目。" }));
            return;
        }

        const visibleItems = timelineExpanded ? timeline : timeline.slice(0, TIMELINE_PREVIEW_LIMIT);
        visibleItems.forEach(it => timelineEl.appendChild(renderTimelineItem(it)));

        if (timeline.length > TIMELINE_PREVIEW_LIMIT) {
            const moreWrap = el("div", { class: "timeline-more" });
            const moreBtn = el("button", {
                class: "btn-mini timeline-more-btn",
                type: "button",
                text: timelineExpanded ? "收起时间轴" : `展开其余 ${timeline.length - TIMELINE_PREVIEW_LIMIT} 条`
            });
            moreBtn.addEventListener("click", () => {
                timelineExpanded = !timelineExpanded;
                renderTimeline(currentTimeline);
            });
            moreWrap.appendChild(moreBtn);
            timelineEl.appendChild(moreWrap);
        }
    }

    async function loadDetail() {
        const loading = document.getElementById("loading");
        const error = document.getElementById("error");
        const header = document.getElementById("header");
        const grid = document.getElementById("grid");
        const newsCard = document.getElementById("newsCard");
        const analysisCard = document.getElementById("analysisCard");
        const sortBtn = document.getElementById("sortBtn");

        if (detailAbortController) {
            detailAbortController.abort();
            detailAbortController = null;
        }
        const seq = ++detailRequestSeq;
        const controller = new AbortController();
        detailAbortController = controller;

        try {
            error.classList.add("hidden");
            sortBtn.textContent = (currentSort === "asc") ? "切换倒序" : "切换正序";

            const resp = await fetch(`/api/topics/${TOPIC_ID}?sort=${currentSort}`, {
                method: "GET",
                cache: "no-store",
                signal: controller.signal
            });
            if (!resp.ok) throw new Error("请求失败");
            const data = await resp.json();
            if (seq !== detailRequestSeq) return;
            const topic = data.topic || {};

            document.getElementById("topicName").textContent = topic.name || "未命名专题";
            document.getElementById("startTag").textContent = `发布时间 ${fmtTime(topic.start_time)}`;
            document.getElementById("updatedTag").textContent = `更新时间 ${fmtTime(topic.updated_time)}`;
            document.getElementById("heatTag").textContent = `热度 ${Number(topic.heat_score || 0).toFixed(1)}`;

            const summary = (topic.summary || "").trim();
            if (summary) {
                document.getElementById("summaryText").textContent = summary;
                document.getElementById("summaryBox").classList.remove("hidden");
            } else {
                document.getElementById("summaryBox").classList.add("hidden");
            }

            currentTimeline = data.timeline || [];
            renderTimeline(currentTimeline);

            const recordContent = (topic.record || "").trim();
            const recordEl = document.getElementById("record");
            if (recordContent) {
                recordEl.innerHTML = UI.renderSafeMarkdown(recordContent);
                recordEl.classList.remove("text");
                recordEl.classList.add("markdown-body");
            } else {
                recordEl.textContent = "暂无专题综述（等待更多时间轴条目或下一次更新）。";
                recordEl.classList.add("text");
                recordEl.classList.remove("markdown-body");
            }

            const newsListEl = document.getElementById("newsList");
            newsListEl.innerHTML = "";
            const news = data.news || [];

            if (news.length) {
                const groups = {};
                news.forEach(n => {
                    const s = n.source || "未知来源";
                    if (!groups[s]) groups[s] = [];
                    groups[s].push(n);
                });

                const sortedSources = Object.keys(groups).sort((a, b) => groups[b].length - groups[a].length);

                for (const src of sortedSources) {
                    const items = groups[src];
                    const groupCard = el("div", { class: "news-card source-group" });

                    const groupHeader = el("div", { class: "source-header" });
                    groupHeader.addEventListener("click", () => toggleSourceGroup(groupHeader));
                    groupHeader.innerHTML = `
                        <div class="source-title-row">
                            <span class="source-name">${UI.escapeHtml(src)}</span>
                            <span class="source-count-badge">${items.length}</span>
                        </div>
                        <span class="toggle-icon">▼</span>
                    `;
                    groupCard.appendChild(groupHeader);

                    const list = el("div", { class: "source-list hidden" });
                    items.forEach(n => {
                        const itemRow = el("div", { class: "source-item-row" });
                        const newsId = Number(n.id || 0);
                        const safeNewsUrl = UI.safeExternalUrl(n.url);
                        const titleNode = newsId > 0
                            ? el("button", {
                                type: "button",
                                class: "source-link",
                                text: n.title || "(无标题)",
                                onClick: () => newsModal.open(newsId)
                            })
                            : (safeNewsUrl
                                ? el("a", {
                                    class: "source-link",
                                    href: safeNewsUrl,
                                    target: "_blank",
                                    rel: "noopener noreferrer",
                                    text: n.title || "(无标题)"
                                })
                                : el("span", { class: "source-link", text: n.title || "(无标题)" }));

                        const timeSpan = el("span", { class: "source-time", text: fmtTime(n.time) });
                        itemRow.appendChild(titleNode);
                        itemRow.appendChild(timeSpan);
                        list.appendChild(itemRow);
                    });
                    groupCard.appendChild(list);
                    newsListEl.appendChild(groupCard);
                }
                newsCard.classList.remove("hidden");
            } else {
                newsCard.classList.add("hidden");
            }

            header.classList.remove("hidden");
            grid.classList.remove("hidden");
            document.getElementById("trendCard").classList.remove("hidden");
            analysisCard.classList.remove("hidden");
            loading.style.display = "none";
            await loadTopicTrends(false);
            await loadTopicAnalysis(topic, news);
        } catch (e) {
            if (e && e.name === "AbortError") return;
            if (seq !== detailRequestSeq) return;
            error.classList.remove("hidden");
            error.textContent = "加载失败，请稍后重试。";
            loading.style.display = "none";
        } finally {
            if (seq === detailRequestSeq) detailAbortController = null;
        }
    }

    function isMobileScreen() {
        return window.innerWidth <= 768;
    }

    function renderWordCloud(words) {
        const container = document.getElementById("topicWordCloud");
        container.innerHTML = "";
        if (!words || words.length === 0) {
            container.innerHTML = '<div class="analysis-empty">暂无数据</div>';
            return;
        }
        let maxVal = 0;
        let minVal = Infinity;
        words.forEach(w => {
            if (w.value > maxVal) maxVal = w.value;
            if (w.value < minVal) minVal = w.value;
        });
        const isMobile = isMobileScreen();
        const minSize = isMobile ? 0.76 : 0.82;
        const maxSize = isMobile ? 1.35 : 1.72;
        const maxWords = isMobile ? 45 : 72;
        const displayWords = words.sort((a, b) => b.value - a.value).slice(0, maxWords);
        displayWords.forEach((w) => {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = `cloud-tag report-clickable-term tone-${getTermTone(w)}`;
            btn.textContent = w.name;
            btn.title = "点击查看词项分析";
            btn.addEventListener("click", () => termModal.open(w.name));
            let size = minSize;
            if (maxVal > minVal) {
                size = minSize + ((w.value - minVal) / (maxVal - minVal)) * (maxSize - minSize);
            }
            btn.style.fontSize = size + "rem";
            container.appendChild(btn);
        });
    }

    function renderSourceChart(sourceData) {
        if (chartSource) chartSource.dispose();
        const container = document.getElementById("topicChartSource");
        const theme = UI.getChartTheme();
        const rows = (sourceData || []).slice().sort((a, b) => Number(b.value || 0) - Number(a.value || 0)).slice(0, 10).reverse();
        if (!rows.length) {
            container.innerHTML = '<div class="analysis-empty">暂无数据</div>';
            return;
        }
        container.innerHTML = "";
        chartSource = echarts.init(container);
        chartSource.setOption({
            tooltip: Object.assign({ trigger: "axis", axisPointer: { type: "shadow" } }, getTooltipStyle(theme)),
            grid: { left: 8, right: 24, top: 10, bottom: 10, containLabel: true },
            xAxis: {
                type: "value",
                axisLabel: { color: theme.axisColor },
                splitLine: { lineStyle: { type: "dashed", color: theme.gridColor } }
            },
            yAxis: {
                type: "category",
                data: rows.map(r => r.name),
                axisLabel: { color: theme.textColor, width: 96, overflow: "truncate" },
                axisLine: { lineStyle: { color: theme.gridColor } },
                axisTick: { show: false }
            },
            series: [{
                name: "报道数",
                type: "bar",
                barMaxWidth: 18,
                data: rows.map((r, idx) => ({
                    value: Number(r.value || 0),
                    itemStyle: { color: TS_CHART_COLORS[idx % TS_CHART_COLORS.length], borderRadius: [0, 6, 6, 0] }
                }))
            }]
        });
    }

    function renderSentimentChart(sentimentData) {
        if (chartSentiment) chartSentiment.dispose();
        const container = document.getElementById("topicChartSentiment");
        const theme = UI.getChartTheme();
        chartSentiment = echarts.init(container);
        const isMobile = isMobileScreen();
        chartSentiment.setOption({
            color: ["#10b981", "#f59e0b", "#ef4444"],
            tooltip: Object.assign({ trigger: "item" }, getTooltipStyle(theme)),
            legend: { bottom: "0%", textStyle: { color: theme.axisColor } },
            series: [{
                name: "情感",
                type: "pie",
                radius: isMobile ? ["40%", "66%"] : ["46%", "72%"],
                center: ["50%", "44%"],
                avoidLabelOverlap: false,
                itemStyle: { borderRadius: 6, borderColor: theme.pieBorder, borderWidth: 3 },
                label: { show: false, position: "center" },
                emphasis: { label: { show: true, fontSize: isMobile ? "14" : "18", fontWeight: "bold", color: theme.textColor } },
                data: sentimentData || []
            }]
        });
    }

    function renderCorrelationChart(data) {
        if (chartCorrelation) {
            chartCorrelation.dispose();
            chartCorrelation = null;
        }
        const container = document.getElementById("topicChartCorrelation");
        if (!container) return;
        const isMobile = isMobileScreen();
        const theme = UI.getChartTheme();
        if (!data || !data.nodes || data.nodes.length === 0) {
            container.innerHTML = '<div class="analysis-empty">暂无数据</div>';
            return;
        }
        container.innerHTML = "";
        chartCorrelation = echarts.init(container);
        const nodes = styleCooccurrenceNodes(data.nodes || []);
        chartCorrelation.setOption({
            tooltip: Object.assign({ trigger: "item" }, getTooltipStyle(theme)),
            series: [{
                type: "graph",
                layout: "force",
                data: nodes,
                links: data.links,
                roam: true,
                label: { show: !isMobile, position: "right", distance: 8 },
                force: { repulsion: isMobile ? 100 : 200, edgeLength: isMobile ? 50 : 80 },
                lineStyle: { color: theme.edgeColor, width: 1.2, curveness: 0.3 },
                emphasis: { focus: "adjacency", lineStyle: { width: 2.2, color: theme.edgeEmphasisColor } }
            }]
        });
    }

    function renderFreqTrendChart(data) {
        if (chartFreqTrend) {
            chartFreqTrend.dispose();
            chartFreqTrend = null;
        }
        const container = document.getElementById("topicChartFreqTrend");
        if (!container) return;
        const isMobile = isMobileScreen();
        const theme = UI.getChartTheme();
        if (!data || !data.series) {
            container.innerHTML = '<div class="analysis-empty">暂无数据</div>';
            return;
        }
        container.innerHTML = "";
        chartFreqTrend = echarts.init(container);
        chartFreqTrend.setOption({
            color: TS_CHART_COLORS,
            tooltip: Object.assign({ trigger: "axis" }, getTooltipStyle(theme)),
            legend: { top: 0, type: "scroll", textStyle: { color: theme.axisColor } },
            grid: { left: "3%", right: "4%", bottom: "8%", containLabel: true },
            xAxis: { type: "category", data: data.dates || [], axisLabel: { color: theme.axisColor, rotate: isMobile ? 45 : 0 }, axisLine: { lineStyle: { color: theme.gridColor } } },
            yAxis: { type: "value", axisLabel: { color: theme.axisColor }, splitLine: { lineStyle: { type: "dashed", color: theme.gridColor } } },
            series: data.series || []
        });
    }

    function renderSentimentTrendChart(data) {
        if (chartSentimentTrend) {
            chartSentimentTrend.dispose();
            chartSentimentTrend = null;
        }
        const container = document.getElementById("topicChartSentimentTrend");
        if (!container) return;
        const isMobile = isMobileScreen();
        const theme = UI.getChartTheme();
        if (!data || !data.series) {
            container.innerHTML = '<div class="analysis-empty">暂无数据</div>';
            return;
        }
        container.innerHTML = "";
        chartSentimentTrend = echarts.init(container);
        chartSentimentTrend.setOption({
            color: TS_CHART_COLORS,
            tooltip: Object.assign({ trigger: "axis" }, getTooltipStyle(theme)),
            legend: { top: 0, type: "scroll", textStyle: { color: theme.axisColor } },
            grid: { left: "3%", right: "4%", bottom: "3%", containLabel: true },
            xAxis: { type: "category", data: data.dates || [], axisLabel: { color: theme.axisColor, rotate: isMobile ? 45 : 0 }, axisLine: { lineStyle: { color: theme.gridColor } } },
            yAxis: [
                { type: "value", name: isMobile ? "" : "数量", nameTextStyle: { color: theme.axisColor }, axisLabel: { color: theme.axisColor }, splitLine: { lineStyle: { type: "dashed", color: theme.gridColor } } },
                { type: "value", name: isMobile ? "" : "分值", nameTextStyle: { color: theme.axisColor }, axisLabel: { color: theme.axisColor }, splitLine: { show: false } }
            ],
            series: data.series || []
        });
    }

    function renderTrendMetrics(metrics) {
        const el = document.getElementById("trendMetrics");
        const items = [
            ["相关新闻", metrics.news_count || 0],
            ["时间轴节点", metrics.timeline_count || 0],
            ["累计热度", Number(metrics.total_heat || 0).toFixed(1)],
            ["平均情绪", Number(metrics.avg_sentiment || 0).toFixed(1)],
            ["媒体来源", metrics.source_count || 0],
            ["峰值日期", metrics.peak_day || "-"],
        ];
        el.innerHTML = items.map(([label, value]) => `
            <div class="trend-metric">
                <div class="trend-metric-value">${value}</div>
                <div class="trend-metric-label">${label}</div>
            </div>
        `).join("");
    }

    function ensureTrendChart(current, id) {
        if (current) current.dispose();
        const container = document.getElementById(id);
        container.innerHTML = "";
        return echarts.init(container);
    }

    function renderTrendHeatChart(data) {
        chartTrendHeat = ensureTrendChart(chartTrendHeat, "topicTrendHeat");
        const theme = UI.getChartTheme();
        const dates = data.dates || [];
        chartTrendHeat.setOption({
            color: [TS_HEAT_COLOR, "#3b82f6"],
            tooltip: Object.assign({ trigger: "axis" }, getTooltipStyle(theme)),
            legend: { top: 0, textStyle: { color: theme.axisColor } },
            grid: { left: "3%", right: "4%", bottom: "3%", containLabel: true },
            xAxis: { type: "category", data: dates, axisLabel: { color: theme.axisColor, rotate: isMobileScreen() ? 45 : 0 }, axisLine: { lineStyle: { color: theme.gridColor } } },
            yAxis: [
                { type: "value", name: "热度", nameTextStyle: { color: theme.axisColor }, axisLabel: { color: theme.axisColor }, splitLine: { lineStyle: { type: "dashed", color: theme.gridColor } } },
                { type: "value", name: "数量", nameTextStyle: { color: theme.axisColor }, axisLabel: { color: theme.axisColor }, splitLine: { show: false } }
            ],
            series: [
                { name: "热度", type: "line", smooth: true, areaStyle: { opacity: 0.08 }, lineStyle: { width: 3 }, data: data.series?.heat || [] },
                { name: "报道量", type: "bar", yAxisIndex: 1, itemStyle: { borderRadius: [5, 5, 0, 0] }, data: data.series?.news_count || [] }
            ]
        });
    }

    function renderTrendSentimentChart(data) {
        chartTrendSentiment = ensureTrendChart(chartTrendSentiment, "topicTrendSentiment");
        const theme = UI.getChartTheme();
        chartTrendSentiment.setOption({
            color: ["#10b981", "#f59e0b", "#ef4444", "#3b82f6"],
            tooltip: Object.assign({ trigger: "axis" }, getTooltipStyle(theme)),
            legend: { top: 0, textStyle: { color: theme.axisColor } },
            grid: { left: "3%", right: "4%", bottom: "3%", containLabel: true },
            xAxis: { type: "category", data: data.dates || [], axisLabel: { color: theme.axisColor, rotate: isMobileScreen() ? 45 : 0 }, axisLine: { lineStyle: { color: theme.gridColor } } },
            yAxis: [
                { type: "value", name: "数量", nameTextStyle: { color: theme.axisColor }, axisLabel: { color: theme.axisColor }, splitLine: { lineStyle: { type: "dashed", color: theme.gridColor } } },
                { type: "value", name: "分值", min: 0, max: 100, nameTextStyle: { color: theme.axisColor }, axisLabel: { color: theme.axisColor }, splitLine: { show: false } }
            ],
            series: [
                { name: "正面", type: "bar", stack: "sentiment", data: data.series?.positive || [] },
                { name: "中立", type: "bar", stack: "sentiment", data: data.series?.neutral || [] },
                { name: "负面", type: "bar", stack: "sentiment", data: data.series?.negative || [] },
                { name: "平均情绪", type: "line", yAxisIndex: 1, smooth: true, data: data.series?.avg_sentiment || [] }
            ]
        });
    }

    function renderTrendLineChart(data, id, current, seriesKey) {
        if (current) current.dispose();
        const container = document.getElementById(id);
        if (!container) return null;
        const theme = UI.getChartTheme();
        const series = data.series?.[seriesKey] || [];
        if (!series.length) {
            container.innerHTML = '<div class="analysis-empty">暂无数据</div>';
            return null;
        }
        container.innerHTML = "";
        const chart = echarts.init(container);
        chart.setOption({
            color: TS_CHART_COLORS,
            tooltip: Object.assign({ trigger: "axis" }, getTooltipStyle(theme)),
            legend: { type: "scroll", top: 0, textStyle: { color: theme.axisColor } },
            grid: { left: "3%", right: "4%", bottom: "3%", containLabel: true },
            xAxis: { type: "category", data: data.dates || [], axisLabel: { color: theme.axisColor, rotate: isMobileScreen() ? 45 : 0 }, axisLine: { lineStyle: { color: theme.gridColor } } },
            yAxis: { type: "value", axisLabel: { color: theme.axisColor }, splitLine: { lineStyle: { type: "dashed", color: theme.gridColor } } },
            series
        });
        return chart;
    }

    async function loadTopicTrends(force) {
        if (topicTrendLoaded && !force) return;
        const btn = document.getElementById("refreshTrendBtn");
        const hint = document.getElementById("trendHint");
        btn.disabled = true;
        btn.textContent = "加载中...";
        hint.textContent = "正在聚合专题相关新闻趋势";
        try {
            const res = await fetch(`/api/topics/${TOPIC_ID}/trends`, { method: "GET", cache: "no-store" });
            if (!res.ok) throw new Error("请求失败");
            const data = await res.json();
            lastTrendData = data;
            renderTrendMetrics(data.metrics || {});
            renderTrendHeatChart(data);
            renderTrendSentimentChart(data);
            chartTrendSource = renderTrendLineChart(data, "topicTrendSource", chartTrendSource, "source");
            chartTrendKeyword = renderTrendLineChart(data, "topicTrendKeyword", chartTrendKeyword, "keyword");
            const metric = data.metrics || {};
            hint.textContent = `覆盖 ${data.dates?.length || 0} 天，峰值日期 ${metric.peak_day || "-"}`;
            topicTrendLoaded = true;
        } catch (e) {
            document.getElementById("trendMetrics").innerHTML = '<div class="analysis-empty">趋势数据加载失败</div>';
            hint.textContent = "趋势数据加载失败";
        } finally {
            btn.disabled = false;
            btn.textContent = "刷新趋势";
        }
    }

    async function loadTopicAnalysis(topic, newsList) {
        const name = (topic.name || "").trim();
        const start = topic.start_time ? topic.start_time.substring(0, 10) : "";
        const end = topic.updated_time ? topic.updated_time.substring(0, 10) : "";
        const ids = (newsList || []).map(n => n.id).filter(Boolean);
        const signature = `${topic.id || ""}|${ids.join(",")}|${start}|${end}`;
        if (!name || topicAnalysisSignature === signature) {
            return;
        }
        if (!ids.length) {
            topicNegativeTerms = [];
            topicPositiveTerms = [];
            renderWordCloud([]);
            renderSourceChart([]);
            renderSentimentChart([]);
            renderCorrelationChart({});
            renderFreqTrendChart({});
            renderSentimentTrendChart({});
            return;
        }
        topicAnalysisSignature = signature;
        try {
            const params = new URLSearchParams({
                ids: ids.join(","),
                start_date: start,
                end_date: end,
                limit: "2000",
                nocache: "1"
            });
            const res = await fetch(`/api/report/analysis?${params.toString()}`, { method: "GET", cache: "no-store" });
            if (!res.ok) throw new Error("请求失败");
            const data = await res.json();
            const charts = data.charts || {};
            lastAnalysisCharts = charts;
            topicNegativeTerms = (charts.neg_keywords || []).map(t => String(t).trim()).filter(Boolean);
            topicPositiveTerms = (charts.pos_keywords || []).map(t => String(t).trim()).filter(Boolean);
            renderWordCloud(charts.word_cloud || []);
            renderSourceChart(charts.source || []);
            renderSentimentChart(charts.sentiment_dist || []);
            renderCorrelationChart(charts.correlation || {});
            renderFreqTrendChart(charts.freq_trend || {});
            renderSentimentTrendChart(charts.sentiment_trend || {});
        } catch (e) {
            topicNegativeTerms = [];
            topicPositiveTerms = [];
            renderWordCloud([]);
            renderSourceChart([]);
            renderSentimentChart([]);
            renderCorrelationChart({});
            renderFreqTrendChart({});
            renderSentimentTrendChart({});
        }
    }

    function bindStaticEvents() {
        const regenBtn = document.getElementById("regenBtn");
        const sortBtn = document.getElementById("sortBtn");
        const refreshTrendBtn = document.getElementById("refreshTrendBtn");
        if (regenBtn) regenBtn.addEventListener("click", regenerateOverview);
        if (sortBtn) sortBtn.addEventListener("click", toggleSort);
        if (refreshTrendBtn) refreshTrendBtn.addEventListener("click", () => loadTopicTrends(true));
        document.addEventListener("keydown", (e) => {
            if (e.key !== "Escape") return;
            const newsEl = document.getElementById("newsDetailModal");
            const newsStacked = Boolean(newsEl && newsEl.classList.contains("stacked"));
            if (newsModal.isOpen() && newsStacked) newsModal.close();
            else if (termModal.isOpen()) termModal.close();
            else if (newsModal.isOpen()) newsModal.close();
        });
        UI.onThemeChange(() => {
            if (lastTrendData) {
                renderTrendHeatChart(lastTrendData);
                renderTrendSentimentChart(lastTrendData);
                chartTrendSource = renderTrendLineChart(lastTrendData, "topicTrendSource", chartTrendSource, "source");
                chartTrendKeyword = renderTrendLineChart(lastTrendData, "topicTrendKeyword", chartTrendKeyword, "keyword");
            }
            if (lastAnalysisCharts) {
                renderSourceChart(lastAnalysisCharts.source || []);
                renderSentimentChart(lastAnalysisCharts.sentiment_dist || []);
                renderCorrelationChart(lastAnalysisCharts.correlation || {});
                renderFreqTrendChart(lastAnalysisCharts.freq_trend || {});
                renderSentimentTrendChart(lastAnalysisCharts.sentiment_trend || {});
            }
        });
    }

    function disposeAllTopicCharts() {
        [
            chartSource, chartSentiment, chartCorrelation, chartFreqTrend, chartSentimentTrend,
            chartTrendHeat, chartTrendSentiment, chartTrendSource, chartTrendKeyword
        ].forEach((c) => {
            if (c) {
                try { c.dispose(); } catch (e) {}
            }
        });
        chartSource = chartSentiment = chartCorrelation = chartFreqTrend = chartSentimentTrend = null;
        chartTrendHeat = chartTrendSentiment = chartTrendSource = chartTrendKeyword = null;
    }

    window.addEventListener("resize", UI.debounce(() => {
        if (chartSource) chartSource.resize();
        if (chartSentiment) chartSentiment.resize();
        if (chartCorrelation) chartCorrelation.resize();
        if (chartFreqTrend) chartFreqTrend.resize();
        if (chartSentimentTrend) chartSentimentTrend.resize();
        if (chartTrendHeat) chartTrendHeat.resize();
        if (chartTrendSentiment) chartTrendSentiment.resize();
        if (chartTrendSource) chartTrendSource.resize();
        if (chartTrendKeyword) chartTrendKeyword.resize();
    }, 180));
    window.addEventListener("pagehide", () => {
        if (detailAbortController) detailAbortController.abort();
        disposeAllTopicCharts();
    });

    bindStaticEvents();
    loadDetail();
