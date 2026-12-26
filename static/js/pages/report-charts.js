// 本文件承载报告页的所有 ECharts 图表渲染、热词云、AI 综述词项高亮及深浅色主题实时重绘逻辑。
(function (global) {
    "use strict";

    const UI = global.TrendSonarUI;

    let chartTrend = null;
    let chartSource = null;
    let chartSentiment = null;
    let chartCorrelation = null;
    let chartFreqTrend = null;
    let chartSentimentTrend = null;

    // 缓存最近一次图表数据，供切换深浅色主题时无损重绘。
    const lastPayloads = {
        trend: null,
        source: null,
        sentiment: null,
        correlation: null,
        freqTrend: null,
        sentimentTrend: null
    };

    let clickableTerms = [];
    let negativeTerms = [];
    let positiveTerms = [];

    function isMobileScreen() {
        return global.innerWidth < 768;
    }

    function getTooltipBase(theme) {
        return {
            backgroundColor: theme.tooltipBg,
            borderColor: theme.tooltipBorder,
            borderWidth: 1,
            padding: [10, 12],
            extraCssText: "box-shadow:0 12px 28px rgba(15,23,42,0.16);border-radius:10px;",
            textStyle: { color: theme.textColor }
        };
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
        return UI.styleCooccurrenceNodes((nodes || []).map(function (node) {
            return Object.assign({}, node, { sentiment: getTermToneWithReportContext(node) });
        }));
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
                span.title = "点击查看词项分析";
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
        lastPayloads.trend = trendData;
        if (chartTrend) chartTrend.dispose();
        const el = document.getElementById("chartTrend");
        if (!el || !global.echarts) return;
        chartTrend = global.echarts.init(el);

        if (!trendData || (!trendData.category_series && !trendData.counts)) {
            chartTrend.clear();
            return;
        }

        const theme = UI.getChartTheme();
        const series = [];
        const legendData = [];
        const isMobile = isMobileScreen();

        if (trendData.category_series && trendData.category_series.length > 0) {
            trendData.category_series.forEach(function (s, idx) {
                series.push(Object.assign({}, s, {
                    itemStyle: Object.assign({}, s.itemStyle || {}, {
                        color: UI.TS_CHART_COLORS[idx % UI.TS_CHART_COLORS.length],
                        borderRadius: 0,
                        opacity: 0.92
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
                itemStyle: { color: UI.TS_COUNT_COLOR, borderRadius: [4, 4, 0, 0], opacity: 0.92 }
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
            tooltip: Object.assign({
                trigger: "axis",
                formatter: function (params) {
                    if (!Array.isArray(params) || !params.length) return "";
                    let res = UI.escapeHtml(params[0].name) + "<br/>";
                    params.forEach(function (item) {
                        let val = item.value;
                        if (item.seriesName === "平均热度" && typeof val === "number") val = val.toFixed(2);
                        res += item.marker + " " + UI.escapeHtml(item.seriesName) + ": " + UI.escapeHtml(val) + "<br/>";
                    });
                    return res;
                }
            }, getTooltipBase(theme)),
            legend: {
                data: legendData,
                bottom: 0,
                type: "scroll",
                icon: "roundRect",
                itemWidth: 10,
                itemHeight: 7,
                textStyle: { color: theme.axisColor, fontWeight: 600, fontSize: 11 }
            },
            grid: {
                top: 16,
                bottom: isMobile ? "18%" : "14%",
                left: "2%",
                right: "2%",
                containLabel: true
            },
            xAxis: {
                type: "category",
                data: trendData.dates || [],
                axisLine: { lineStyle: { color: theme.gridColor } },
                axisTick: { show: false },
                axisLabel: { color: theme.axisColor, rotate: isMobile ? 45 : 0, interval: isMobile ? "auto" : 0 }
            },
            yAxis: [
                { type: "value", axisLabel: { color: theme.axisColor }, axisLine: { show: false }, axisTick: { show: false }, splitLine: { lineStyle: { type: "dashed", color: theme.gridColor } } },
                { type: "value", axisLabel: { color: theme.axisColor }, axisLine: { show: false }, axisTick: { show: false }, splitLine: { show: false } }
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
        const minSize = isMobile ? 0.78 : 0.84;
        const maxSize = isMobile ? 1.32 : 1.65;
        const maxWords = isMobile ? 45 : 72;

        const displayWords = words.slice().sort(function (a, b) { return b.value - a.value; }).slice(0, maxWords);
        clickableTerms = displayWords.map(function (w) { return String(w.name || "").trim(); }).filter(Boolean).slice(0, 80);
        negativeTerms.forEach(function (term) {
            if (term && !clickableTerms.includes(term)) clickableTerms.push(term);
        });

        const aiContent = document.getElementById("aiContent");
        if (aiContent && aiContent.innerHTML.trim()) {
            aiContent.innerHTML = enhanceClickableAnalysis(aiContent.innerHTML);
        }

        const frag = document.createDocumentFragment();
        displayWords.forEach(function (w) {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "cloud-tag report-clickable-term tone-" + getTermToneWithReportContext(w);
            btn.textContent = w.name;
            btn.title = "点击查看词项分析";
            btn.dataset.term = w.name;
            let size = minSize;
            if (maxVal > minVal) {
                size = minSize + ((w.value - minVal) / (maxVal - minVal)) * (maxSize - minSize);
            }
            btn.style.fontSize = size + "rem";
            frag.appendChild(btn);
        });
        container.appendChild(frag);
    }

    /**
     * 媒体来源分布使用水平 Top 10 柱状图，避免来源众多时饼图标签重叠截断。
     */
    function renderSourceChart(sourceData) {
        lastPayloads.source = sourceData;
        if (chartSource) chartSource.dispose();
        const el = document.getElementById("chartSource");
        if (!el || !global.echarts) return;
        const rows = (sourceData || []).slice()
            .sort(function (a, b) { return Number(b.value || 0) - Number(a.value || 0); })
            .slice(0, 10)
            .reverse();
        if (!rows.length) {
            el.innerHTML = '<div class="analysis-empty">暂无来源数据</div>';
            chartSource = null;
            return;
        }
        el.innerHTML = "";
        chartSource = global.echarts.init(el);
        const theme = UI.getChartTheme();

        chartSource.setOption({
            tooltip: Object.assign({ trigger: "axis", axisPointer: { type: "shadow" } }, getTooltipBase(theme)),
            grid: { left: 8, right: 28, top: 8, bottom: 10, containLabel: true },
            xAxis: {
                type: "value",
                axisLabel: { color: theme.axisColor },
                splitLine: { lineStyle: { type: "dashed", color: theme.gridColor } }
            },
            yAxis: {
                type: "category",
                data: rows.map(function (r) { return r.name; }),
                axisLabel: { color: theme.textColor, fontSize: 12, width: 100, overflow: "truncate" },
                axisLine: { lineStyle: { color: theme.gridColor } },
                axisTick: { show: false }
            },
            series: [{
                name: "报道数",
                type: "bar",
                barMaxWidth: 20,
                label: { show: true, position: "right", color: theme.axisColor, fontSize: 11 },
                data: rows.map(function (r, idx) {
                    return {
                        value: Number(r.value || 0),
                        itemStyle: {
                            color: UI.TS_CHART_COLORS[idx % UI.TS_CHART_COLORS.length],
                            borderRadius: [0, 6, 6, 0]
                        }
                    };
                })
            }]
        });
    }

    function renderSentimentChart(sentimentData) {
        lastPayloads.sentiment = sentimentData;
        if (chartSentiment) chartSentiment.dispose();
        const el = document.getElementById("chartSentiment");
        if (!el || !global.echarts) return;
        chartSentiment = global.echarts.init(el);
        const isMobile = isMobileScreen();
        const theme = UI.getChartTheme();

        chartSentiment.setOption({
            color: ["#10b981", "#f59e0b", "#ef4444"],
            tooltip: Object.assign({ trigger: "item" }, getTooltipBase(theme)),
            legend: {
                bottom: "0%",
                icon: "circle",
                itemWidth: 8,
                itemHeight: 8,
                textStyle: { color: theme.axisColor, fontWeight: 600, fontSize: 11 }
            },
            series: [{
                name: "情感",
                type: "pie",
                radius: isMobile ? ["44%", "68%"] : ["50%", "74%"],
                center: ["50%", "44%"],
                minAngle: 8,
                avoidLabelOverlap: false,
                itemStyle: { borderRadius: 8, borderColor: theme.pieBorder, borderWidth: 3 },
                label: { show: false, position: "center" },
                emphasis: {
                    label: { show: true, fontSize: isMobile ? 14 : 18, fontWeight: "bold", color: theme.textColor },
                    scale: true,
                    scaleSize: 4
                },
                data: sentimentData || []
            }]
        });
    }

    function renderCorrelationChart(data) {
        lastPayloads.correlation = data;
        if (chartCorrelation) chartCorrelation.dispose();
        const el = document.getElementById("chartCorrelation");
        if (!el || !global.echarts) return;
        chartCorrelation = global.echarts.init(el);
        const isMobile = isMobileScreen();
        const theme = UI.getChartTheme();

        if (!data || !data.nodes || !data.nodes.length) {
            chartCorrelation.clear();
            return;
        }

        chartCorrelation.setOption({
            tooltip: Object.assign({ trigger: "item" }, getTooltipBase(theme)),
            series: [{
                type: "graph",
                layout: "force",
                data: styleNodesWithReportContext(data.nodes || []),
                links: data.links || [],
                roam: true,
                label: { show: !isMobile, position: "right", distance: 8 },
                force: { repulsion: isMobile ? 100 : 200, edgeLength: isMobile ? 50 : 80 },
                lineStyle: { color: theme.edgeColor, width: 1.2, curveness: 0.3 },
                emphasis: { focus: "adjacency", lineStyle: { width: 2.2, color: theme.edgeEmphasisColor } }
            }]
        });
    }

    function renderFreqTrendChart(data) {
        lastPayloads.freqTrend = data;
        if (chartFreqTrend) chartFreqTrend.dispose();
        const el = document.getElementById("chartFreqTrend");
        if (!el || !global.echarts) return;
        chartFreqTrend = global.echarts.init(el);
        const isMobile = isMobileScreen();
        const theme = UI.getChartTheme();
        if (!data || !data.series) {
            chartFreqTrend.clear();
            return;
        }
        chartFreqTrend.setOption({
            color: UI.TS_CHART_COLORS,
            tooltip: Object.assign({ trigger: "axis" }, getTooltipBase(theme)),
            legend: { bottom: 0, type: "scroll", textStyle: { color: theme.axisColor } },
            grid: { top: 18, left: "3%", right: "4%", bottom: isMobile ? "18%" : "14%", containLabel: true },
            xAxis: { type: "category", data: data.dates || [], axisLabel: { color: theme.axisColor }, axisLine: { lineStyle: { color: theme.gridColor } } },
            yAxis: { type: "value", axisLabel: { color: theme.axisColor }, splitLine: { lineStyle: { type: "dashed", color: theme.gridColor } } },
            series: data.series
        });
    }

    function renderSentimentTrendChart(data) {
        lastPayloads.sentimentTrend = data;
        if (chartSentimentTrend) chartSentimentTrend.dispose();
        const el = document.getElementById("chartSentimentTrend");
        if (!el || !global.echarts) return;
        chartSentimentTrend = global.echarts.init(el);
        const isMobile = isMobileScreen();
        const theme = UI.getChartTheme();
        if (!data || !data.series) {
            chartSentimentTrend.clear();
            return;
        }
        chartSentimentTrend.setOption({
            color: UI.TS_CHART_COLORS,
            tooltip: Object.assign({ trigger: "axis" }, getTooltipBase(theme)),
            legend: { bottom: 0, type: "scroll", textStyle: { color: theme.axisColor } },
            grid: { top: 24, left: "3%", right: "4%", bottom: isMobile ? "18%" : "14%", containLabel: true },
            xAxis: { type: "category", data: data.dates || [], axisLabel: { color: theme.axisColor }, axisLine: { lineStyle: { color: theme.gridColor } } },
            yAxis: [
                { type: "value", name: "文章数", nameTextStyle: { color: theme.axisColor }, axisLabel: { color: theme.axisColor }, splitLine: { lineStyle: { type: "dashed", color: theme.gridColor } } },
                { type: "value", name: "情感分", min: 0, max: 100, nameTextStyle: { color: theme.axisColor }, axisLabel: { color: theme.axisColor }, splitLine: { show: false } }
            ],
            series: data.series
        });
    }

    function rerenderForTheme() {
        if (lastPayloads.trend) renderTrendChart(lastPayloads.trend);
        if (lastPayloads.source) renderSourceChart(lastPayloads.source);
        if (lastPayloads.sentiment) renderSentimentChart(lastPayloads.sentiment);
        if (lastPayloads.correlation) renderCorrelationChart(lastPayloads.correlation);
        if (lastPayloads.freqTrend) renderFreqTrendChart(lastPayloads.freqTrend);
        if (lastPayloads.sentimentTrend) renderSentimentTrendChart(lastPayloads.sentimentTrend);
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
    UI.onThemeChange(rerenderForTheme);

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
