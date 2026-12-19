// 本文件承载报告页的所有 ECharts 图表渲染、热词云与 AI 综述词项高亮逻辑，便于与报告业务流程解耦。
(function (global) {
    "use strict";

    const UI = global.TrendSonarUI;
    const TS_AXIS_COLOR = "rgba(71, 85, 105, 0.76)";
    const TS_GRID_COLOR = "rgba(148, 163, 184, 0.18)";

    let chartTrend = null;
    let chartSource = null;
    let chartSentiment = null;
    let chartCorrelation = null;
    let chartFreqTrend = null;
    let chartSentimentTrend = null;

    let clickableTerms = [];
    let negativeTerms = [];
    let positiveTerms = [];

    function isMobileScreen() {
        return global.innerWidth < 768;
    }

    function setSentimentTerms(negList, posList) {
        negativeTerms = (negList || []).map(function (t) { return String(t || "").trim(); }).filter(Boolean);
        positiveTerms = (posList || []).map(function (t) { return String(t || "").trim(); }).filter(Boolean);
    }

    function getTermToneWithReportContext(word) {
        const name = String(typeof word === "string" ? word : (word && word.name) || "").trim();
        if (negativeTerms.includes(name)) return "negative";
        if (positiveTerms.includes(name)) return "positive";
        return UI.getTermTone(word);
    }

    function styleNodesWithReportContext(nodes) {
        return (nodes || []).map(function (node) {
            const tone = getTermToneWithReportContext(node);
            const palette = UI.TERM_TONE_COLORS[tone] || UI.TERM_TONE_COLORS.entity;
            const rawSize = Number(node.symbolSize || node.value || 32);
            const symbolSize = Math.max(26, Math.min(58, rawSize));
            return Object.assign({}, node, {
                symbol: UI.buildCooccurrenceSymbol(tone),
                symbolSize: symbolSize,
                itemStyle: Object.assign({}, node.itemStyle || {}, {
                    color: palette.main,
                    borderColor: palette.stroke,
                    shadowBlur: 0
                }),
                label: Object.assign({}, node.label || {}, {
                    color: palette.main,
                    fontWeight: 750
                })
            });
        });
    }

    /**
     * 输入: 已经过 DOMPurify 清洗的 HTML 文本
     * 输出: 注入可点击词项标签后的 HTML 文本
     * 作用: 使用 DOMParser 在离线文档中遍历纯文本节点，避免操作未消毒 DOM。
     */
    function enhanceClickableAnalysis(safeHtml) {
        if (!safeHtml || !clickableTerms.length) return safeHtml || "";
        const terms = Array.from(new Set(clickableTerms))
            .filter(function (t) { return t && t.length >= 2; })
            .sort(function (a, b) { return b.length - a.length; })
            .slice(0, 80);
        if (!terms.length) return safeHtml;

        const doc = new DOMParser().parseFromString(safeHtml, "text/html");
        const box = doc.body;
        const pattern = new RegExp("(" + terms.map(UI.escapeRegExp).join("|") + ")", "g");
        const walker = doc.createTreeWalker(box, NodeFilter.SHOW_TEXT, {
            acceptNode: function (node) {
                const parent = node.parentElement;
                if (!parent || parent.closest("a,button,.report-clickable-term,script,style")) {
                    return NodeFilter.FILTER_REJECT;
                }
                pattern.lastIndex = 0;
                return pattern.test(node.nodeValue || "") ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT;
            }
        });
        const textNodes = [];
        while (walker.nextNode()) textNodes.push(walker.currentNode);
        textNodes.forEach(function (node) {
            pattern.lastIndex = 0;
            const frag = doc.createDocumentFragment();
            const text = node.nodeValue || "";
            let last = 0;
            text.replace(pattern, function (match, _g, offset) {
                if (offset > last) frag.appendChild(doc.createTextNode(text.slice(last, offset)));
                const span = doc.createElement("span");
                span.className = "report-clickable-term";
                span.textContent = match;
                span.title = "点击查看分析";
                span.dataset.term = match;
                span.setAttribute("role", "button");
                span.tabIndex = 0;
                frag.appendChild(span);
                last = offset + match.length;
                return match;
            });
            if (last < text.length) frag.appendChild(doc.createTextNode(text.slice(last)));
            node.parentNode.replaceChild(frag, node);
        });
        return box.innerHTML;
    }

    function renderTrendChart(trendData) {
        if (chartTrend) chartTrend.dispose();
        const el = document.getElementById("chartTrend");
        if (!el || !global.echarts) return;
        chartTrend = global.echarts.init(el);

        if (!trendData || (!trendData.category_series && !trendData.counts)) {
            chartTrend.clear();
            return;
        }

        const series = [];
        const legendData = [];
        const isMobile = isMobileScreen();

        if (trendData.category_series && trendData.category_series.length > 0) {
            trendData.category_series.forEach(function (s, idx) {
                series.push(Object.assign({}, s, {
                    itemStyle: Object.assign({}, s.itemStyle || {}, {
                        color: UI.TS_CHART_COLORS[idx % UI.TS_CHART_COLORS.length],
                        borderRadius: 0,
                        opacity: 0.9
                    }),
                    barMaxWidth: 28,
                    emphasis: { focus: "series" }
                }));
                legendData.push(s.name);
            });
        } else if (trendData.counts) {
            series.push({
                name: "文章数",
                type: "bar",
                data: trendData.counts,
                barMaxWidth: 28,
                itemStyle: { color: UI.TS_COUNT_COLOR, borderRadius: [4, 4, 0, 0], opacity: 0.9 }
            });
            legendData.push("文章数");
        } else {
            chartTrend.clear();
            return;
        }

        if (trendData.avg_heats) {
            series.push({
                name: "平均热度",
                type: "line",
                yAxisIndex: 1,
                data: trendData.avg_heats,
                itemStyle: { color: UI.TS_HEAT_COLOR },
                smooth: true,
                lineStyle: { width: 2.5, color: UI.TS_HEAT_COLOR },
                showSymbol: false
            });
            legendData.push("平均热度");
        }

        chartTrend.setOption({
            tooltip: {
                trigger: "axis",
                backgroundColor: "rgba(255,255,255,0.98)",
                borderColor: "rgba(15,23,42,0.1)",
                borderWidth: 1,
                padding: [10, 12],
                extraCssText: "box-shadow:0 12px 30px rgba(15,23,42,0.12);border-radius:12px;",
                textStyle: { color: "#334155" },
                formatter: function (params) {
                    if (!Array.isArray(params) || !params.length) return "";
                    let res = UI.escapeHtml(params[0].name) + "<br/>";
                    params.forEach(function (item) {
                        let val = item.value;
                        if (item.seriesName === "平均热度" && typeof val === "number") {
                            val = val.toFixed(2);
                        }
                        res += item.marker + " " + UI.escapeHtml(item.seriesName) + ": " + UI.escapeHtml(val) + "<br/>";
                    });
                    return res;
                }
            },
            legend: {
                data: legendData,
                bottom: 0,
                type: "scroll",
                icon: "roundRect",
                itemWidth: 10,
                itemHeight: 7,
                textStyle: { color: TS_AXIS_COLOR, fontWeight: 600, fontSize: 11 },
                padding: isMobile ? [5, 10] : 5
            },
            grid: {
                top: 18,
                bottom: isMobile ? "18%" : "14%",
                left: isMobile ? "2%" : "3%",
                right: isMobile ? "2%" : "3%",
                containLabel: true
            },
            xAxis: {
                type: "category",
                data: trendData.dates || [],
                axisLine: { lineStyle: { color: "#e2e8f0" } },
                axisTick: { show: false },
                axisLabel: { color: "#64748b", rotate: isMobile ? 45 : 0, interval: isMobile ? "auto" : 0 }
            },
            yAxis: [
                { type: "value", name: "", axisLabel: { color: TS_AXIS_COLOR }, axisLine: { show: false }, axisTick: { show: false }, splitLine: { lineStyle: { type: "dashed", color: TS_GRID_COLOR } } },
                { type: "value", name: "", axisLabel: { color: TS_AXIS_COLOR }, axisLine: { show: false }, axisTick: { show: false }, splitLine: { show: false } }
            ],
            color: UI.TS_CHART_COLORS,
            series: series
        });
    }

    function renderWordCloud(words) {
        const container = document.getElementById("wordCloud");
        if (!container) return;
        container.innerHTML = "";

        if (!words || !words.length) {
            clickableTerms = [];
            container.innerHTML = '<div class="analysis-empty">暂无数据</div>';
            return;
        }

        let maxVal = 0;
        let minVal = Infinity;
        words.forEach(function (w) {
            if (w.value > maxVal) maxVal = w.value;
            if (w.value < minVal) minVal = w.value;
        });

        const isMobile = isMobileScreen();
        const minSize = isMobile ? 0.76 : 0.82;
        const maxSize = isMobile ? 1.35 : 1.72;
        const maxWords = isMobile ? 45 : 72;

        const displayWords = words.slice().sort(function (a, b) { return b.value - a.value; }).slice(0, maxWords);
        clickableTerms = displayWords
            .map(function (w) { return String(w.name || "").trim(); })
            .filter(Boolean)
            .slice(0, 80);

        negativeTerms.forEach(function (term) {
            if (term && !clickableTerms.includes(term)) clickableTerms.push(term);
        });

        const aiContent = document.getElementById("aiContent");
        if (aiContent && aiContent.innerHTML.trim()) {
            aiContent.innerHTML = enhanceClickableAnalysis(aiContent.innerHTML);
        }

        const frag = document.createDocumentFragment();
        displayWords.forEach(function (w) {
            const span = document.createElement("span");
            span.className = "cloud-tag report-clickable-term tone-" + getTermToneWithReportContext(w);
            span.textContent = w.name;
            span.title = "点击查看分析";
            span.dataset.term = w.name;
            span.setAttribute("role", "button");
            span.tabIndex = 0;
            let size = minSize;
            if (maxVal > minVal) {
                size = minSize + ((w.value - minVal) / (maxVal - minVal)) * (maxSize - minSize);
            }
            span.style.fontSize = size + "rem";
            frag.appendChild(span);
        });
        container.appendChild(frag);
    }

    function renderSourceChart(sourceData) {
        if (chartSource) chartSource.dispose();
        const el = document.getElementById("chartSource");
        if (!el || !global.echarts) return;
        chartSource = global.echarts.init(el);
        const isMobile = isMobileScreen();

        chartSource.setOption({
            color: UI.TS_CHART_COLORS,
            tooltip: {
                trigger: "item",
                backgroundColor: "rgba(255,255,255,0.98)",
                borderColor: "rgba(15,23,42,0.1)",
                padding: [10, 12],
                extraCssText: "box-shadow:0 12px 30px rgba(15,23,42,0.12);border-radius:12px;"
            },
            legend: {
                show: isMobile,
                type: "scroll",
                orient: "horizontal",
                left: "center",
                bottom: 0,
                icon: "circle",
                itemWidth: 8,
                itemHeight: 8,
                textStyle: { color: TS_AXIS_COLOR, fontWeight: 600, fontSize: 11 }
            },
            series: [{
                name: "来源",
                type: "pie",
                radius: isMobile ? ["44%", "68%"] : ["40%", "62%"],
                center: isMobile ? ["50%", "42%"] : ["50%", "48%"],
                minAngle: 8,
                data: sourceData || [],
                itemStyle: { borderRadius: 8, borderColor: "#fff", borderWidth: 4 },
                label: { show: !isMobile, color: "#334155", fontSize: 11, fontWeight: 700, formatter: "{b}\n{d}%" },
                labelLine: { show: !isMobile, smooth: true, length: 18, length2: 12, lineStyle: { color: "rgba(100, 116, 139, 0.5)" } },
                emphasis: { scale: true, scaleSize: 4 }
            }]
        });
    }

    function renderSentimentChart(sentimentData) {
        if (chartSentiment) chartSentiment.dispose();
        const el = document.getElementById("chartSentiment");
        if (!el || !global.echarts) return;
        chartSentiment = global.echarts.init(el);
        const isMobile = isMobileScreen();

        chartSentiment.setOption({
            color: ["#10b981", "#f59e0b", "#ef4444"],
            tooltip: {
                trigger: "item",
                backgroundColor: "rgba(255,255,255,0.98)",
                borderColor: "rgba(15,23,42,0.1)",
                padding: [10, 12],
                extraCssText: "box-shadow:0 12px 30px rgba(15,23,42,0.12);border-radius:12px;"
            },
            legend: {
                bottom: "0%",
                icon: "circle",
                itemWidth: 8,
                itemHeight: 8,
                textStyle: { color: TS_AXIS_COLOR, fontWeight: 600, fontSize: 11 }
            },
            series: [{
                name: "情感",
                type: "pie",
                radius: isMobile ? ["44%", "68%"] : ["50%", "74%"],
                center: ["50%", "42%"],
                minAngle: 8,
                avoidLabelOverlap: false,
                itemStyle: { borderRadius: 8, borderColor: "#fff", borderWidth: 4 },
                label: { show: false, position: "center" },
                emphasis: { label: { show: true, fontSize: isMobile ? "14" : "18", fontWeight: "bold", color: "#0f172a" }, scale: true, scaleSize: 4 },
                data: sentimentData || []
            }]
        });
    }

    function renderCorrelationChart(data) {
        if (chartCorrelation) chartCorrelation.dispose();
        const el = document.getElementById("chartCorrelation");
        if (!el || !global.echarts) return;
        chartCorrelation = global.echarts.init(el);
        const isMobile = isMobileScreen();

        if (!data || !data.nodes || !data.nodes.length) {
            chartCorrelation.clear();
            return;
        }

        chartCorrelation.setOption({
            tooltip: { trigger: "item" },
            series: [{
                type: "graph",
                layout: "force",
                data: styleNodesWithReportContext(data.nodes || []),
                links: data.links || [],
                roam: true,
                label: { show: !isMobile, position: "right", distance: 8 },
                force: { repulsion: isMobile ? 100 : 200, edgeLength: isMobile ? 50 : 80 },
                lineStyle: { color: "rgba(148, 163, 184, 0.48)", width: 1.2, curveness: 0.3 },
                emphasis: { focus: "adjacency", lineStyle: { width: 2.2, color: "rgba(71, 85, 105, 0.72)" } }
            }]
        });
    }

    function renderFreqTrendChart(data) {
        if (chartFreqTrend) chartFreqTrend.dispose();
        const el = document.getElementById("chartFreqTrend");
        if (!el || !global.echarts) return;
        chartFreqTrend = global.echarts.init(el);
        const isMobile = isMobileScreen();
        if (!data || !data.series) {
            chartFreqTrend.clear();
            return;
        }
        chartFreqTrend.setOption({
            tooltip: { trigger: "axis" },
            legend: { bottom: 0, type: "scroll" },
            grid: { bottom: isMobile ? "15%" : "10%" },
            xAxis: { type: "category", data: data.dates || [] },
            yAxis: { type: "value" },
            series: data.series
        });
    }

    function renderSentimentTrendChart(data) {
        if (chartSentimentTrend) chartSentimentTrend.dispose();
        const el = document.getElementById("chartSentimentTrend");
        if (!el || !global.echarts) return;
        chartSentimentTrend = global.echarts.init(el);
        const isMobile = isMobileScreen();
        if (!data || !data.series) {
            chartSentimentTrend.clear();
            return;
        }
        chartSentimentTrend.setOption({
            tooltip: { trigger: "axis" },
            legend: { bottom: 0, type: "scroll" },
            grid: { bottom: isMobile ? "15%" : "10%" },
            xAxis: { type: "category", data: data.dates || [] },
            yAxis: [
                { type: "value", name: "文章数" },
                { type: "value", name: "情感分", min: 0, max: 100 }
            ],
            series: data.series
        });
    }

    function resizeAll() {
        [chartTrend, chartSource, chartSentiment, chartCorrelation, chartFreqTrend, chartSentimentTrend].forEach(function (c) {
            if (c) {
                try { c.resize(); } catch (e) {}
            }
        });
    }

    function disposeAll() {
        [chartTrend, chartSource, chartSentiment, chartCorrelation, chartFreqTrend, chartSentimentTrend].forEach(function (c) {
            if (c) {
                try { c.dispose(); } catch (e) {}
            }
        });
        chartTrend = chartSource = chartSentiment = chartCorrelation = chartFreqTrend = chartSentimentTrend = null;
    }

    global.addEventListener("resize", UI.debounce(resizeAll, 180));
    global.addEventListener("pagehide", disposeAll);

    global.TrendSonarReportCharts = {
        setSentimentTerms: setSentimentTerms,
        enhanceClickableAnalysis: enhanceClickableAnalysis,
        renderTrendChart: renderTrendChart,
        renderWordCloud: renderWordCloud,
        renderSourceChart: renderSourceChart,
        renderSentimentChart: renderSentimentChart,
        renderCorrelationChart: renderCorrelationChart,
        renderFreqTrendChart: renderFreqTrendChart,
        renderSentimentTrendChart: renderSentimentTrendChart,
        resizeAll: resizeAll,
        disposeAll: disposeAll
    };
})(window);
