// 本文件提供全站复用的词项分析弹窗控制器，统一处理请求竞态取消、LRU 缓存与 ECharts 生命周期管理。
(function (global) {
    "use strict";

    /**
     * 输入: 弹窗 DOM ID 与可选扩展参数/回调配置
     * 输出: 词项分析弹窗控制器 `{ open, close, changeRange, isOpen, disposeCharts }`
     * 作用: 消除首页、报告页、专题详情页的重复词项分析代码，并防止弹窗关闭后延迟渲染导致的 ECharts 内存泄漏。
     */
    function createTermAnalysisModal(config) {
        const UI = global.TrendSonarUI;
        const opts = config || {};
        const modal = document.getElementById(opts.modalId || "termAnalysisModal");
        const closeBtn = document.getElementById(opts.closeBtnId || "termAnalysisCloseBtn");
        const titleEl = document.getElementById(opts.titleId || "termAnalysisTitle");
        const bodyEl = document.getElementById(opts.bodyId || "termAnalysisBody");
        const otherModalId = opts.otherModalId || "newsDetailModal";
        const defaultRange = opts.defaultRange || "year";

        let activeState = { term: "", range: defaultRange };
        let lastData = null;
        let abortController = null;
        let requestSeq = 0;
        let renderTimer = null;
        let lastFocusedEl = null;
        const cache = new Map();
        const CACHE_LIMIT = 12;

        let chartTrend = null;
        let chartSentiment = null;
        let chartCooccurrence = null;

        function isMobileScreen() {
            return global.innerWidth <= 768;
        }

        function disposeCharts() {
            if (renderTimer) {
                clearTimeout(renderTimer);
                renderTimer = null;
            }
            [chartTrend, chartSentiment, chartCooccurrence].forEach(function (chart) {
                if (chart) {
                    try { chart.dispose(); } catch (e) {}
                }
            });
            chartTrend = null;
            chartSentiment = null;
            chartCooccurrence = null;
        }

        function resizeCharts() {
            if (!modal || !modal.classList.contains("show")) return;
            [chartTrend, chartSentiment, chartCooccurrence].forEach(function (chart) {
                if (chart) {
                    try { chart.resize(); } catch (e) {}
                }
            });
        }

        function isOpen() {
            return Boolean(modal && modal.classList.contains("show"));
        }

        function getRangeDates(range) {
            if (range === "all") return { start_date: "", end_date: "" };
            const end = new Date();
            const start = new Date(end);
            if (range === "year") start.setFullYear(start.getFullYear() - 1);
            else if (range === "7d") start.setDate(start.getDate() - 7);
            else start.setDate(start.getDate() - 30);
            return {
                start_date: UI.formatLocalDate(start),
                end_date: UI.formatLocalDate(end)
            };
        }

        function rememberCache(key, data) {
            if (!key) return;
            if (cache.has(key)) cache.delete(key);
            cache.set(key, data);
            while (cache.size > CACHE_LIMIT) {
                cache.delete(cache.keys().next().value);
            }
        }

        function close() {
            requestSeq += 1;
            if (abortController) {
                abortController.abort();
                abortController = null;
            }
            disposeCharts();
            if (!modal) return;
            modal.classList.remove("show");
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

        function renderShell(loading) {
            disposeCharts();
            if (!bodyEl) return;
            bodyEl.innerHTML =
                '<div class="term-range-toolbar">' +
                    '<button type="button" class="' + (activeState.range === "30d" ? "active" : "") + '" data-term-modal-range="30d">最近30天</button>' +
                    '<button type="button" class="' + (activeState.range === "year" ? "active" : "") + '" data-term-modal-range="year">1年内</button>' +
                    '<button type="button" class="' + (activeState.range === "all" ? "active" : "") + '" data-term-modal-range="all">所有时间</button>' +
                "</div>" +
                '<div class="term-analysis-status ' + (loading ? "loading" : "") + '">' + (loading ? "正在汇总词项数据..." : "") + "</div>" +
                '<div id="termMetrics" class="term-metrics">' +
                    "<div><strong>-</strong><span>相关报道</span></div>" +
                    "<div><strong>-</strong><span>总热度</span></div>" +
                    "<div><strong>-</strong><span>情绪均值</span></div>" +
                "</div>" +
                '<div class="term-analysis-grid">' +
                    '<div class="term-chart-card"><div class="term-section-title">热度与报道量</div><div id="termTrendChart" class="term-chart"></div></div>' +
                    '<div class="term-chart-card"><div class="term-section-title">情绪变化</div><div id="termSentimentChart" class="term-chart"></div></div>' +
                    '<div class="term-chart-card full"><div class="term-section-title">关键词共现关系图谱</div><div id="termCooccurrenceChart" class="term-chart large"></div></div>' +
                "</div>" +
                '<div class="term-news-section">' +
                    '<div class="term-section-title">相关报道</div>' +
                    '<div id="termNewsList" class="term-news-list"><div class="detail-empty">等待数据...</div></div>' +
                "</div>";
        }

        function renderNewsList(items) {
            if (!items || !items.length) return '<div class="detail-empty">暂无相关报道</div>';
            return items.map(function (item) {
                const time = item.time ? new Date(item.time).toLocaleString("zh-CN") : "-";
                const newsId = Number(item.id || 0);
                const safeUrl = UI.safeExternalUrl(item.url);
                const titleHtml = (newsId > 0 && typeof opts.onOpenNewsDetail === "function")
                    ? '<button type="button" class="detail-inline-link" data-term-modal-news-id="' + newsId + '">' + UI.escapeHtml(item.title || "(无标题)") + "</button>"
                    : (safeUrl
                        ? '<a class="detail-inline-link" href="' + UI.escapeHtml(safeUrl) + '" target="_blank" rel="noopener noreferrer">' + UI.escapeHtml(item.title || "(无标题)") + "</a>"
                        : "<span>" + UI.escapeHtml(item.title || "(无标题)") + "</span>");
                return '<div class="term-news-item">' +
                    titleHtml +
                    '<div class="term-news-meta">' +
                        "<span>" + UI.escapeHtml(item.source || "未知来源") + "</span>" +
                        "<span>" + UI.escapeHtml(time) + "</span>" +
                        "<span>热度 " + Number(item.heat || 0).toFixed(1) + "</span>" +
                    "</div>" +
                "</div>";
            }).join("");
        }

        function renderCharts(data) {
            if (!global.echarts || !data) return;
            const theme = UI.getChartTheme();
            const tooltipStyle = {
                backgroundColor: theme.tooltipBg,
                borderColor: theme.tooltipBorder,
                borderWidth: 1,
                textStyle: { color: theme.textColor }
            };
            const trendEl = document.getElementById("termTrendChart");
            if (trendEl) {
                if (chartTrend) chartTrend.dispose();
                chartTrend = global.echarts.init(trendEl);
                const trend = data.trend || {};
                chartTrend.setOption({
                    color: [UI.TS_COUNT_COLOR, UI.TS_HEAT_COLOR],
                    tooltip: Object.assign({ trigger: "axis" }, tooltipStyle),
                    legend: { bottom: 0, textStyle: { color: theme.axisColor } },
                    grid: { left: 42, right: 44, top: 44, bottom: 44 },
                    xAxis: { type: "category", data: trend.dates || [], axisLabel: { color: theme.axisColor }, axisLine: { lineStyle: { color: theme.gridColor } } },
                    yAxis: [
                        { type: "value", name: "报道量", nameGap: 12, nameTextStyle: { color: theme.axisColor }, axisLabel: { color: theme.axisColor }, splitLine: { lineStyle: { type: "dashed", color: theme.gridColor } } },
                        { type: "value", name: "热度", nameGap: 12, nameTextStyle: { color: theme.axisColor }, axisLabel: { color: theme.axisColor }, splitLine: { show: false } }
                    ],
                    series: [
                        { name: "报道量", type: "bar", data: trend.count || [], itemStyle: { color: UI.TS_COUNT_COLOR, borderRadius: [5, 5, 0, 0] } },
                        { name: "热度", type: "line", yAxisIndex: 1, smooth: true, data: trend.heat || [], itemStyle: { color: UI.TS_HEAT_COLOR }, lineStyle: { width: 3, color: UI.TS_HEAT_COLOR }, areaStyle: { opacity: 0.08, color: UI.TS_HEAT_COLOR } }
                    ]
                });
            }

            const sentEl = document.getElementById("termSentimentChart");
            if (sentEl) {
                if (chartSentiment) chartSentiment.dispose();
                chartSentiment = global.echarts.init(sentEl);
                const st = data.sentiment_trend || {};
                chartSentiment.setOption({
                    color: UI.TS_CHART_COLORS,
                    tooltip: Object.assign({ trigger: "axis" }, tooltipStyle),
                    legend: { bottom: 0, textStyle: { color: theme.axisColor } },
                    grid: { left: 40, right: 24, top: 28, bottom: 42 },
                    xAxis: { type: "category", data: st.dates || [], axisLabel: { color: theme.axisColor }, axisLine: { lineStyle: { color: theme.gridColor } } },
                    yAxis: { type: "value", min: 0, max: 100, axisLabel: { color: theme.axisColor }, splitLine: { lineStyle: { type: "dashed", color: theme.gridColor } } },
                    series: st.series || []
                });
            }

            const coEl = document.getElementById("termCooccurrenceChart");
            if (coEl) {
                if (chartCooccurrence) chartCooccurrence.dispose();
                chartCooccurrence = global.echarts.init(coEl);
                const co = data.cooccurrence || {};
                const nodes = UI.styleCooccurrenceNodes(co.nodes || []);
                chartCooccurrence.setOption({
                    tooltip: Object.assign({ trigger: "item" }, tooltipStyle),
                    series: [{
                        type: "graph",
                        layout: "force",
                        roam: true,
                        data: nodes,
                        links: co.links || [],
                        label: { show: !isMobileScreen(), position: "right", distance: 8 },
                        force: { repulsion: 180, edgeLength: 70 },
                        lineStyle: { color: theme.edgeColor, width: 1.2, curveness: 0.25 },
                        emphasis: { focus: "adjacency", lineStyle: { width: 2.2, color: theme.edgeEmphasisColor } }
                    }]
                });
            }
        }

        function renderData(data, currentSeq, extraOpts) {
            if (!modal || !isOpen() || currentSeq !== requestSeq) return;
            lastData = data;
            const summary = data.summary || {};
            const status = bodyEl ? bodyEl.querySelector(".term-analysis-status") : null;
            if (status) {
                status.classList.remove("loading");
                status.textContent = (extraOpts && extraOpts.fromCache)
                    ? "已使用最近一次分析结果"
                    : "分析完成" + (summary.elapsed_ms ? "（" + summary.elapsed_ms + "ms）" : "");
            }
            const metrics = document.getElementById("termMetrics");
            if (metrics) {
                metrics.innerHTML =
                    "<div><strong>" + Number(summary.related_count || 0) + "</strong><span>相关报道</span></div>" +
                    "<div><strong>" + Number(summary.total_heat || 0).toFixed(1) + "</strong><span>总热度</span></div>" +
                    "<div><strong>" + Number(summary.avg_sentiment || 0).toFixed(1) + "</strong><span>情绪均值</span></div>";
            }
            const newsList = document.getElementById("termNewsList");
            if (newsList) newsList.innerHTML = renderNewsList(data.related_news || []);

            if (renderTimer) clearTimeout(renderTimer);
            renderTimer = setTimeout(function () {
                renderTimer = null;
                if (!isOpen() || currentSeq !== requestSeq) return;
                renderCharts(data);
            }, 30);
        }

        async function load(term, range, openModal) {
            if (!modal || !bodyEl) return;
            const cleanTerm = String(term || "").trim();
            if (!cleanTerm) return;
            const useRange = range || defaultRange;
            activeState = { term: cleanTerm, range: useRange };
            const currentSeq = ++requestSeq;

            if (titleEl) titleEl.textContent = cleanTerm;
            if (abortController) {
                abortController.abort();
                abortController = null;
            }
            renderShell(true);
            if (openModal || !isOpen()) {
                if (!isOpen()) lastFocusedEl = document.activeElement;
                modal.classList.add("show");
                modal.setAttribute("aria-hidden", "false");
                document.body.classList.add("modal-open");
                if (closeBtn) closeBtn.focus();
            }

            try {
                const params = new URLSearchParams({ term: cleanTerm, range: useRange });
                const dates = getRangeDates(useRange);
                if (dates.start_date) params.set("start_date", dates.start_date);
                if (dates.end_date) params.set("end_date", dates.end_date);
                if (typeof opts.getExtraParams === "function") {
                    const extra = opts.getExtraParams(useRange) || {};
                    Object.keys(extra).forEach(function (k) {
                        const v = extra[k];
                        if (v !== undefined && v !== null && String(v).trim() !== "") {
                            params.set(k, String(v).trim());
                        }
                    });
                }

                const cacheKey = params.toString();
                const cached = cache.get(cacheKey);
                if (cached) {
                    renderData(cached, currentSeq, { fromCache: true });
                    return;
                }

                abortController = new AbortController();
                const resp = await fetch("/api/report/term-analysis?" + cacheKey, {
                    cache: "no-store",
                    signal: abortController.signal
                });
                if (!resp.ok) throw new Error("HTTP " + resp.status);
                const data = await resp.json();
                if (currentSeq !== requestSeq || !isOpen()) return;
                rememberCache(cacheKey, data);
                renderData(data, currentSeq, { fromCache: false });
            } catch (e) {
                if (e && e.name === "AbortError") return;
                if (currentSeq !== requestSeq || !isOpen()) return;
                bodyEl.innerHTML = '<div class="detail-empty">加载失败：' + UI.escapeHtml((e && e.message) || "未知错误") + "</div>";
            } finally {
                if (currentSeq === requestSeq) abortController = null;
            }
        }

        function open(term, range) {
            return load(term, range || defaultRange, true);
        }

        function changeRange(range) {
            if (!activeState.term) return;
            return load(activeState.term, range || defaultRange, false);
        }

        if (closeBtn) closeBtn.addEventListener("click", close);
        if (modal) {
            modal.addEventListener("click", function (e) {
                if (e.target === modal) close();
            });
        }
        if (bodyEl) {
            bodyEl.addEventListener("click", function (e) {
                const rangeBtn = e.target.closest("[data-term-modal-range]");
                if (rangeBtn) {
                    changeRange(rangeBtn.dataset.termModalRange || defaultRange);
                    return;
                }
                const newsBtn = e.target.closest("[data-term-modal-news-id]");
                if (newsBtn && typeof opts.onOpenNewsDetail === "function") {
                    const id = Number(newsBtn.dataset.termModalNewsId || 0);
                    if (id > 0) opts.onOpenNewsDetail(id, { replace: true });
                }
            });
        }

        global.addEventListener("resize", UI.debounce(resizeCharts, 180));
        global.addEventListener("pagehide", disposeCharts);
        UI.onThemeChange(function () {
            if (isOpen() && lastData) renderCharts(lastData);
        });

        return {
            open: open,
            close: close,
            changeRange: changeRange,
            isOpen: isOpen,
            disposeCharts: disposeCharts
        };
    }

    global.TrendSonarTermModal = {
        create: createTermAnalysisModal
    };
})(window);
