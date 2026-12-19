// 本文件承载报告页的生成、历史切换、AI 流式综述、URL 同步、列表懒加载与共享弹窗联动。
(function () {
    "use strict";

    const UI = window.TrendSonarUI;
    const Charts = window.TrendSonarReportCharts;

    const reportPageDataEl = document.getElementById("page-data");
    const reportPageData = reportPageDataEl ? JSON.parse(reportPageDataEl.textContent || "{}") : {};
    const NEWS_CATEGORIES = reportPageData.newsCategories || [];
    const IS_ADMIN = reportPageData.isAdmin === true || reportPageData.isAdmin === "true";

    const HOT_NEWS_BATCH_SIZE = 10;
    const HOT_NEWS_FETCH_SIZE = 50;
    const POLL_MAX_DURATION_MS = 5 * 60 * 1000;
    const POLL_MAX_ERRORS = 5;

    let currentReportId = null;
    let currentStreamController = null;
    let historyListAbort = null;
    let reportLoadAbort = null;
    const chartUpdateAborts = {};

    let pollingInterval = null;
    let pollingStartTime = 0;
    let pollingErrorCount = 0;
    let isGeneratingSummary = false;

    let hotNewsState = {
        items: [],
        rendered: 0,
        offset: 0,
        hasMore: false,
        loading: false,
        category: "all",
        observer: null
    };

    // 使用本地时区初始化默认 7 天日期范围。
    const today = new Date();
    const lastWeek = new Date(today);
    lastWeek.setDate(today.getDate() - 7);
    const endDateInput = document.getElementById("endDate");
    const startDateInput = document.getElementById("startDate");
    if (endDateInput) endDateInput.value = UI.formatLocalDate(today);
    if (startDateInput) startDateInput.value = UI.formatLocalDate(lastWeek);

    function normalFilterValue(value) {
        const text = String(value || "").trim();
        return text && text !== "all" ? text : "";
    }

    function getCheckedValues(className, allId) {
        const cbs = Array.from(document.querySelectorAll("." + className));
        if (!cbs.length) return "";
        const allCb = document.getElementById(allId);
        const checked = cbs.filter(function (cb) { return cb.checked; }).map(function (cb) { return cb.value; });
        if (!checked.length || (allCb && allCb.checked) || checked.length === cbs.length) return "";
        return checked.join(",");
    }

    // 共享词项分析与新闻详情弹窗实例。
    const termModal = window.TrendSonarTermModal.create({
        modalId: "termAnalysisModal",
        closeBtnId: "termAnalysisCloseBtn",
        titleId: "termAnalysisTitle",
        bodyId: "termAnalysisBody",
        otherModalId: "newsDetailModal",
        defaultRange: "30d",
        getExtraParams: function () {
            const p = window.currentReportParams || {};
            return {
                category: normalFilterValue(p.category) || getCheckedValues("cat-cb", "cat-all"),
                source: normalFilterValue(p.source) || getCheckedValues("src-cb", "src-all"),
                region: normalFilterValue(p.region) || getCheckedValues("reg-cb", "reg-all")
            };
        },
        onOpenNewsDetail: function (id, opts) {
            newsModal.open(id, opts);
        }
    });

    const newsModal = window.TrendSonarNewsModal.create({
        modalId: "newsDetailModal",
        closeBtnId: "detailCloseBtn",
        titleId: "detailTitle",
        bodyId: "detailBody",
        otherModalId: "termAnalysisModal",
        onOpenTerm: function (term) {
            termModal.open(term);
        },
        onSummaryGenerated: function (id, summary) {
            const box = document.getElementById("summary-" + id);
            if (box) box.innerHTML = renderSummaryHtml(summary, id);
            const item = hotNewsState.items.find(function (i) { return Number(i.id) === Number(id); });
            if (item) item.summary = summary;
        }
    });

    window.openNewsDetail = function (id, options) {
        return newsModal.open(id, options);
    };

    function syncReportUrl(reportId, keyword) {
        try {
            const params = new URLSearchParams();
            if (reportId) params.set("report_id", String(reportId));
            if (keyword) params.set("q", String(keyword));
            const qs = params.toString();
            window.history.replaceState(null, "", window.location.pathname + (qs ? "?" + qs : ""));
        } catch (e) {}
    }

    function toggleSelect(el) {
        document.querySelectorAll(".select-options.show").forEach(function (opt) {
            if (opt !== el.nextElementSibling) opt.classList.remove("show");
        });
        if (el && el.nextElementSibling) el.nextElementSibling.classList.toggle("show");
    }

    function buildCheckboxOption(className, value) {
        const label = document.createElement("label");
        const input = document.createElement("input");
        input.type = "checkbox";
        input.className = className;
        input.value = value;
        input.checked = true;
        const span = document.createElement("span");
        span.textContent = " " + value;
        label.appendChild(input);
        label.appendChild(span);
        return label;
    }

    function populateFilters() {
        const list = document.getElementById("domainOptionsList");
        if (list) {
            list.innerHTML = "";
            NEWS_CATEGORIES.forEach(function (cat) {
                list.appendChild(buildCheckboxOption("cat-cb", cat));
            });
        }
        ["filter-word_cloud", "filter-source", "filter-sentiment", "filter-list"].forEach(function (id) {
            const select = document.getElementById(id);
            if (!select) return;
            select.innerHTML = '<option value="all">全网 (所有领域)</option>';
            NEWS_CATEGORIES.forEach(function (cat) {
                const opt = document.createElement("option");
                opt.value = cat;
                opt.textContent = cat;
                select.appendChild(opt);
            });
        });
    }

    async function populateSourceOptions() {
        try {
            const res = await fetch("/api/sources");
            if (!res.ok) return;
            const sources = await res.json();
            const list = document.getElementById("sourceOptionsList");
            if (!list) return;
            list.innerHTML = "";
            if (Array.isArray(sources) && sources.length > 0) {
                sources.forEach(function (src) { list.appendChild(buildCheckboxOption("src-cb", src)); });
            } else {
                list.innerHTML = '<div class="empty-inline">暂无来源数据</div>';
            }
        } catch (e) {
            console.error("加载媒体源失败", e);
        }
    }

    async function populateRegionOptions() {
        try {
            const res = await fetch("/api/regions");
            if (!res.ok) return;
            const regions = await res.json();
            const list = document.getElementById("regionOptionsList");
            if (!list) return;
            list.innerHTML = "";
            if (Array.isArray(regions) && regions.length > 0) {
                regions.forEach(function (reg) { list.appendChild(buildCheckboxOption("reg-cb", reg)); });
            } else {
                list.innerHTML = '<div class="empty-inline">暂无地区数据</div>';
            }
        } catch (e) {
            console.error("加载地区失败", e);
        }
    }

    function updateGroupTriggerText(cls, textElId, labelName) {
        const cbs = document.querySelectorAll("." + cls);
        const checked = Array.from(cbs).filter(function (cb) { return cb.checked; });
        const textSpan = document.getElementById(textElId);
        if (!textSpan) return;
        if (checked.length === cbs.length || cbs.length === 0) {
            textSpan.textContent = "选择" + labelName + " (全部)";
        } else if (checked.length === 0) {
            textSpan.textContent = "选择" + labelName + " (未选)";
        } else if (checked.length <= 2) {
            textSpan.textContent = checked.map(function (cb) { return cb.value; }).join(", ");
        } else {
            textSpan.textContent = "已选 " + checked.length + " 个" + labelName;
        }
    }

    function toggleGroupAll(cls, checked, textElId, labelName) {
        document.querySelectorAll("." + cls).forEach(function (cb) { cb.checked = checked; });
        updateGroupTriggerText(cls, textElId, labelName);
    }

    function checkGroupState(cls, allId, textElId, labelName) {
        const cbs = Array.from(document.querySelectorAll("." + cls));
        const allCb = document.getElementById(allId);
        if (allCb) allCb.checked = cbs.every(function (cb) { return cb.checked; });
        updateGroupTriggerText(cls, textElId, labelName);
    }

    function showBackgroundNotification() {
        const el = document.getElementById("bgNotification");
        if (el) el.classList.remove("is-hidden");
        const status = document.getElementById("pollingStatus");
        if (status) status.textContent = "正在处理...";
    }

    function stopPolling() {
        if (pollingInterval) {
            clearInterval(pollingInterval);
            pollingInterval = null;
        }
    }

    function hideBackgroundNotification() {
        const el = document.getElementById("bgNotification");
        if (el) el.classList.add("is-hidden");
        stopPolling();
    }

    function startPolling(keyword, baselineId) {
        stopPolling();
        pollingStartTime = Date.now();
        pollingErrorCount = 0;

        pollingInterval = setInterval(async function () {
            if (Date.now() - pollingStartTime > POLL_MAX_DURATION_MS) {
                stopPolling();
                const status = document.getElementById("pollingStatus");
                if (status) status.textContent = "生成耗时较长，请稍后在历史报告中查看";
                return;
            }
            try {
                const url = "/api/report/history?keyword=" + encodeURIComponent(keyword || "") + "&limit=1";
                const res = await fetch(url, { cache: "no-store" });
                if (!res.ok) throw new Error("HTTP " + res.status);
                const data = await res.json();
                pollingErrorCount = 0;
                if (Array.isArray(data) && data.length > 0) {
                    const latest = data[0];
                    const latestId = latest && latest.id ? latest.id : null;
                    if (!latestId) return;
                    if (baselineId === null || latestId !== baselineId) {
                        stopPolling();
                        const status = document.getElementById("pollingStatus");
                        if (status) status.textContent = "生成完成，正在加载...";
                        setTimeout(function () {
                            loadHistoryReport(latestId, keyword);
                            hideBackgroundNotification();
                            loadRecentReports();
                        }, 600);
                    }
                }
            } catch (e) {
                pollingErrorCount += 1;
                if (pollingErrorCount >= POLL_MAX_ERRORS) {
                    stopPolling();
                    const status = document.getElementById("pollingStatus");
                    if (status) status.textContent = "网络异常，已暂停自动检查";
                }
            }
        }, 5000);
    }

    function openSettingsModal() {
        const m = document.getElementById("settingsModal");
        if (m) m.classList.add("show");
    }

    function closeSettingsModal() {
        const m = document.getElementById("settingsModal");
        if (m) m.classList.remove("show");
    }

    function abortCurrentStream() {
        if (currentStreamController) {
            currentStreamController.abort();
            currentStreamController = null;
        }
    }

    async function loadDefaultReport() {
        stopPolling();
        abortCurrentStream();
        if (reportLoadAbort) reportLoadAbort.abort();
        const controller = new AbortController();
        reportLoadAbort = controller;

        const loadingEl = document.getElementById("loading");
        if (loadingEl) loadingEl.style.display = "flex";
        try {
            const res = await fetch("/api/report/analysis", { signal: controller.signal });
            if (!res.ok) throw new Error("HTTP " + res.status);
            const data = await res.json();
            if (reportLoadAbort !== controller) return;
            currentReportId = data.id || null;
            const kwInput = document.getElementById("keyword");
            if (kwInput) kwInput.value = "";
            syncReportUrl(null, "");
            switchView("dashboard");
            renderReport(data, "dashboard");
            loadHistoryList("");
        } catch (e) {
            if (e && e.name === "AbortError") return;
            console.error("加载默认报告失败", e);
        } finally {
            if (reportLoadAbort === controller) {
                reportLoadAbort = null;
                if (loadingEl) loadingEl.style.display = "none";
            }
        }
    }

    async function loadRecentReports() {
        try {
            const res = await fetch("/api/report/recent");
            if (!res.ok) return;
            const reports = await res.json();
            const container = document.getElementById("recentReportsList");
            if (!container) return;
            container.innerHTML = '<span class="recent-label">最近生成:</span>';
            (Array.isArray(reports) ? reports : []).forEach(function (r) {
                const tag = document.createElement("span");
                tag.className = "recent-tag";
                tag.textContent = r.keyword;
                tag.onclick = function () {
                    const kwInput = document.getElementById("keyword");
                    if (kwInput) kwInput.value = r.keyword;
                    loadHistoryReport(r.id, r.keyword);
                };
                container.appendChild(tag);
            });
        } catch (e) {
            console.error("Load recent reports failed", e);
        }
    }

    function toggleHistorySidebar() {
        const sb = document.getElementById("historySidebar");
        if (!sb) return;
        sb.classList.toggle("show");
        if (sb.classList.contains("show")) {
            const keyword = (document.getElementById("keyword")?.value || "").trim();
            loadHistoryList(keyword);
        }
    }

    async function loadHistoryList(keyword) {
        if (historyListAbort) historyListAbort.abort();
        const controller = new AbortController();
        historyListAbort = controller;

        const list = document.getElementById("historyList");
        const title = document.getElementById("historyTitle");
        const quickAccess = document.getElementById("historyQuickAccess");

        if (title) title.textContent = keyword ? (keyword + " - 历史报告") : "大盘 - 历史报告";
        if (list) list.innerHTML = '<div class="empty-inline">加载中...</div>';

        try {
            const url = keyword
                ? "/api/report/history?keyword=" + encodeURIComponent(keyword)
                : "/api/report/history";
            const res = await fetch(url, { signal: controller.signal });
            if (!res.ok) throw new Error("HTTP " + res.status);
            const history = await res.json();
            if (historyListAbort !== controller) return;
            const rows = Array.isArray(history) ? history : [];

            if (quickAccess) {
                quickAccess.innerHTML = "";
                const displayCount = 5;
                const displayItems = rows.slice(0, displayCount);
                const typeMap = { daily: "日报", weekly: "周报", monthly: "月报" };

                displayItems.forEach(function (h) {
                    const tag = document.createElement("div");
                    const typeClass = h.type ? ("qa-" + h.type) : "qa-daily";
                    tag.className = "history-qa-item " + typeClass;
                    const dateShort = String(h.date || "").substring(5, 10);
                    let label = "";
                    if (h.keyword) {
                        label = h.keyword + " " + dateShort;
                        if (!h.type) tag.classList.add("qa-keyword");
                    } else {
                        label = (typeMap[h.type] || h.type || "大盘") + " " + dateShort;
                    }
                    tag.textContent = label;
                    tag.onclick = function () { loadHistoryReport(h.id, keyword); };
                    quickAccess.appendChild(tag);
                });

                if (rows.length > displayCount) {
                    const moreBtn = document.createElement("div");
                    moreBtn.className = "history-qa-more";
                    moreBtn.textContent = "更多...";
                    moreBtn.onclick = toggleHistorySidebar;
                    quickAccess.appendChild(moreBtn);
                }
            }

            if (!list) return;
            list.innerHTML = "";
            if (!rows.length) {
                list.innerHTML = '<div class="empty-inline">暂无历史</div>';
                if (quickAccess) quickAccess.innerHTML = '<span class="empty-inline small">暂无历史报告</span>';
                return;
            }

            const grouped = {};
            rows.forEach(function (h) {
                const datePart = String(h.date || "").split(" ")[0];
                if (!grouped[datePart]) grouped[datePart] = [];
                grouped[datePart].push(h);
            });

            Object.keys(grouped).sort(function (a, b) { return b.localeCompare(a); }).forEach(function (dateStr) {
                const groupTitle = document.createElement("div");
                groupTitle.className = "history-group-title";
                groupTitle.textContent = dateStr;
                list.appendChild(groupTitle);

                grouped[dateStr].forEach(function (h) {
                    const item = document.createElement("div");
                    item.className = "history-item";
                    if (!keyword) {
                        const type = String(h.type || "weekly");
                        const typeMap = { daily: "日报", weekly: "周报", monthly: "月报" };
                        const typeLabel = typeMap[type] || type;
                        const timePart = String(h.date || "").split(" ")[1] || "";
                        item.innerHTML = '<span class="report-tag tag-' + UI.escapeHtml(type) + '">' + UI.escapeHtml(typeLabel) +
                            '</span> <span class="report-time-inline">' + UI.escapeHtml(timePart) + "</span>";
                    } else {
                        item.innerHTML = "<span>" + UI.escapeHtml(String(h.date || "").substring(5)) + "</span>";
                    }
                    item.onclick = function () { loadHistoryReport(h.id, keyword); };
                    list.appendChild(item);
                });
            });
        } catch (e) {
            if (e && e.name === "AbortError") return;
            console.error(e);
            if (list) list.innerHTML = '<div class="empty-inline danger">加载失败</div>';
        } finally {
            if (historyListAbort === controller) historyListAbort = null;
        }
    }

    async function loadHistoryReport(id, keyword) {
        stopPolling();
        abortCurrentStream();
        if (reportLoadAbort) reportLoadAbort.abort();
        const controller = new AbortController();
        reportLoadAbort = controller;

        const loadingEl = document.getElementById("loading");
        if (loadingEl) loadingEl.style.display = "flex";
        try {
            const res = await fetch("/api/report/load/" + encodeURIComponent(id), { signal: controller.signal });
            if (!res.ok) throw new Error("HTTP " + res.status);
            const data = await res.json();
            if (reportLoadAbort !== controller) return;

            currentReportId = id;
            const resolvedKeyword = keyword !== undefined
                ? String(keyword || "")
                : String((data.params && (data.params.keyword || data.params.q)) || "");
            const kwInput = document.getElementById("keyword");
            if (kwInput) kwInput.value = resolvedKeyword;

            const mode = resolvedKeyword ? "keyword" : "dashboard";
            syncReportUrl(id, resolvedKeyword);
            switchView(mode);
            renderReport(data, mode);
            loadHistoryList(resolvedKeyword);
        } catch (e) {
            if (e && e.name === "AbortError") return;
            alert("加载报告失败: " + ((e && e.message) || e));
        } finally {
            if (reportLoadAbort === controller) {
                reportLoadAbort = null;
                if (loadingEl) loadingEl.style.display = "none";
            }
        }
    }

    async function streamAiAnalysis(reportId, keyword) {
        abortCurrentStream();
        const controller = new AbortController();
        currentStreamController = controller;
        const signal = controller.signal;

        const aiContent = document.getElementById("aiContent");
        if (!aiContent) return;
        aiContent.innerHTML = '<div class="inline-loading"><div class="spinner"></div>正在进行 AI 综述分析...</div>';

        let rafId = null;
        try {
            let url = "/api/report/stream_ai?";
            if (reportId) url += "report_id=" + encodeURIComponent(reportId);
            else if (keyword) url += "q=" + encodeURIComponent(keyword);
            else return;

            const response = await fetch(url, { signal: signal });
            if (!response.ok) {
                const errData = await response.json().catch(function () { return {}; });
                throw new Error(errData.detail || response.statusText || ("HTTP " + response.status));
            }

            const reader = response.body.getReader();
            const decoder = new TextDecoder("utf-8");
            let fullText = "";

            const flush = function () {
                if (rafId !== null) {
                    cancelAnimationFrame(rafId);
                    rafId = null;
                }
                if (signal.aborted || currentStreamController !== controller) return;
                if (fullText.trim()) {
                    aiContent.innerHTML = Charts.enhanceClickableAnalysis(UI.renderSafeMarkdown(fullText));
                }
            };
            const scheduleFlush = function () {
                if (rafId !== null) return;
                rafId = requestAnimationFrame(function () {
                    rafId = null;
                    flush();
                });
            };

            while (true) {
                const chunk = await reader.read();
                if (chunk.done) break;
                fullText += decoder.decode(chunk.value, { stream: true });
                scheduleFlush();
            }
            flush();
            if (!fullText.trim() && !signal.aborted) {
                aiContent.innerHTML = '<div class="empty-inline">暂无 AI 分析内容</div>';
            }
        } catch (e) {
            if (e && e.name === "AbortError") return;
            if (currentStreamController !== controller) return;
            console.error("Stream error", e);
            aiContent.innerHTML = '<div class="inline-error">生成中断：' + UI.escapeHtml((e && e.message) || "未知错误") + "</div>";
        } finally {
            if (rafId !== null) cancelAnimationFrame(rafId);
            if (currentStreamController === controller) {
                currentStreamController = null;
            }
        }
    }

    async function generateReport(isBackground) {
        const keyword = (document.getElementById("keyword")?.value || "").trim();
        const start = document.getElementById("startDate")?.value || "";
        const end = document.getElementById("endDate")?.value || "";
        const limit = document.getElementById("limitSelect")?.value || "0";

        const allCb = document.getElementById("cat-all");
        let category = "all";
        if (allCb && !allCb.checked) {
            const selected = Array.from(document.querySelectorAll(".cat-cb:checked")).map(function (cb) { return cb.value; });
            if (!selected.length) {
                alert("请至少选择一个领域");
                return;
            }
            category = selected.join(",");
        }

        const allSrcCb = document.getElementById("src-all");
        let source = "";
        if (allSrcCb && !allSrcCb.checked) {
            source = Array.from(document.querySelectorAll(".src-cb:checked")).map(function (cb) { return cb.value; }).join(",");
        }

        const allRegCb = document.getElementById("reg-all");
        let region = "all";
        if (allRegCb && !allRegCb.checked) {
            const selectedReg = Array.from(document.querySelectorAll(".reg-cb:checked")).map(function (cb) { return cb.value; });
            if (selectedReg.length > 0) region = selectedReg.join(",");
        }

        window.currentReportParams = { keyword: keyword, start_date: start, end_date: end, limit: limit, category: category, source: source, region: region };

        if (isBackground) {
            if (keyword) {
                switchView("keyword");
                ["aiSection", "metricsSection", "tableSection"].forEach(function (id) {
                    const el = document.getElementById(id);
                    if (el) el.classList.add("is-hidden");
                });
            }
            let baselineId = null;
            if (keyword) {
                try {
                    const baselineResp = await fetch("/api/report/history?keyword=" + encodeURIComponent(keyword) + "&limit=1", { cache: "no-store" });
                    const baseline = await baselineResp.json();
                    if (Array.isArray(baseline) && baseline.length > 0) baselineId = baseline[0].id || null;
                } catch (e) {}
            }

            const params = new URLSearchParams({
                q: keyword,
                start_date: start,
                end_date: end,
                category: category === "all" ? "" : category,
                source: source,
                region: region === "all" ? "" : region,
                limit: limit,
                generate_ai: "true"
            });

            const loadingEl = document.getElementById("loading");
            if (loadingEl) loadingEl.style.display = "flex";
            try {
                const res = await fetch("/api/report/generate?" + params.toString(), { method: "POST" });
                const payload = await res.json().catch(function () { return {}; });
                if (!res.ok) throw new Error(payload.detail || "提交失败");

                if (keyword && payload.report_id) {
                    const reportResp = await fetch("/api/report/load/" + payload.report_id, { cache: "no-store" });
                    if (!reportResp.ok) throw new Error("报告加载失败");
                    const data = await reportResp.json();
                    currentReportId = payload.report_id;
                    syncReportUrl(payload.report_id, keyword);
                    switchView("keyword");
                    renderReport(data, "keyword");
                    hideBackgroundNotification();
                    loadRecentReports();
                    loadHistoryList(keyword);
                    return;
                }

                showBackgroundNotification();
                startPolling(keyword, baselineId);
            } catch (e) {
                alert("任务提交失败: " + ((e && e.message) || "请稍后重试"));
            } finally {
                if (loadingEl) loadingEl.style.display = "none";
            }
            return;
        }

        const loadingEl = document.getElementById("loading");
        if (loadingEl) loadingEl.style.display = "flex";
        try {
            const params = new URLSearchParams({
                q: keyword,
                start_date: start,
                end_date: end,
                category: category,
                source: source,
                region: region,
                limit: limit,
                generate_ai: "true"
            });
            const res = await fetch("/api/report/analysis?" + params.toString());
            if (!res.ok) {
                const errBody = await res.json().catch(function () { return {}; });
                throw new Error(errBody.detail || ("HTTP " + res.status));
            }
            const data = await res.json();
            if (data.id) currentReportId = data.id;

            const mode = keyword ? "keyword" : "dashboard";
            syncReportUrl(data.id || null, keyword);
            switchView(mode);
            renderReport(data, mode);
            if (keyword) {
                loadRecentReports();
                loadHistoryList(keyword);
            }

            ["filter-word_cloud", "filter-source", "filter-sentiment", "filter-list"].forEach(function (id) {
                const el = document.getElementById(id);
                if (el) el.value = "all";
            });
        } catch (e) {
            alert("生成失败: " + ((e && e.message) || e));
        } finally {
            if (loadingEl) loadingEl.style.display = "none";
        }
    }

    function switchView(mode) {
        const common = document.getElementById("commonCharts");
        const keyw = document.getElementById("keywordView");
        if (common) common.classList.remove("is-hidden");
        if (mode === "keyword") {
            if (keyw) keyw.classList.remove("is-hidden");
        } else {
            if (keyw) keyw.classList.add("is-hidden");
            const sb = document.getElementById("historySidebar");
            if (sb) sb.classList.remove("show");
        }
    }

    async function updateChart(type, category) {
        if (chartUpdateAborts[type]) chartUpdateAborts[type].abort();
        const controller = new AbortController();
        chartUpdateAborts[type] = controller;

        const keyword = (document.getElementById("keyword")?.value || "").trim();
        const start = document.getElementById("startDate")?.value || "";
        const end = document.getElementById("endDate")?.value || "";
        const p = window.currentReportParams || {};

        try {
            const params = new URLSearchParams({
                type: type,
                q: p.keyword || keyword,
                start_date: p.start_date || start,
                end_date: p.end_date || end,
                category: normalFilterValue(category),
                region: normalFilterValue(p.region) || getCheckedValues("reg-cb", "reg-all"),
                source: normalFilterValue(p.source) || getCheckedValues("src-cb", "src-all")
            });
            if (type === "list") {
                params.set("limit", String(HOT_NEWS_FETCH_SIZE));
                params.set("offset", "0");
            }
            const res = await fetch("/api/report/chart-data?" + params.toString(), { signal: controller.signal });
            if (!res.ok) throw new Error("HTTP " + res.status);
            const data = await res.json();
            if (chartUpdateAborts[type] !== controller) return;

            if (type === "word_cloud") Charts.renderWordCloud(data);
            else if (type === "source") Charts.renderSourceChart(data);
            else if (type === "sentiment") {
                const sentimentDist = Array.isArray(data) ? data : (data.sentiment_dist || []);
                const negKeywords = Array.isArray(data) ? [] : (data.neg_keywords || []);
                const posKeywords = Array.isArray(data) ? [] : (data.pos_keywords || []);
                Charts.setSentimentTerms(negKeywords, posKeywords);
                Charts.renderSentimentChart(sentimentDist);
            } else if (type === "list") {
                renderNewsList(data, { category: category, reset: true, hasMore: Array.isArray(data) && data.length >= HOT_NEWS_FETCH_SIZE });
            }
        } catch (e) {
            if (e && e.name === "AbortError") return;
            console.error("Update chart failed", e);
        } finally {
            if (chartUpdateAborts[type] === controller) delete chartUpdateAborts[type];
        }
    }

    function renderReport(data, mode) {
        window.currentReportParams = data.params || {};
        ["aiSection", "metricsSection", "tableSection"].forEach(function (id) {
            const el = document.getElementById(id);
            if (el) el.classList.remove("is-hidden");
        });

        const s = data.summary || { total: 0, avg_heat: 0, max_heat: 0, sentiment_idx: 50, risk_count: 0, time_range: "-" };
        const avgHeat = Number(s.avg_heat || 0);
        const sentimentIdx = Number(s.sentiment_idx || 0);

        const setTxt = function (id, val) {
            const el = document.getElementById(id);
            if (el) el.textContent = String(val === undefined || val === null ? "-" : val);
        };
        setTxt("valTotal", s.total);
        setTxt("valAvgHeat", avgHeat.toFixed(2));
        setTxt("valMaxHeat", s.max_heat);
        setTxt("valSentiment", sentimentIdx.toFixed(2));
        const elSent = document.getElementById("valSentiment");
        if (elSent) {
            elSent.classList.toggle("is-negative", sentimentIdx < 50);
            elSent.classList.toggle("is-positive", sentimentIdx >= 50);
        }
        setTxt("valRisk", s.risk_count);
        setTxt("valTimeRange", s.time_range);

        const charts = data.charts || {};
        Charts.setSentimentTerms(charts.neg_keywords, charts.pos_keywords);
        Charts.renderTrendChart(charts.trend);
        Charts.renderWordCloud(charts.word_cloud);
        Charts.renderSourceChart(charts.source);
        Charts.renderSentimentChart(charts.sentiment_dist);

        if (mode === "keyword") {
            Charts.renderCorrelationChart(charts.correlation);
            Charts.renderFreqTrendChart(charts.freq_trend);
            Charts.renderSentimentTrendChart(charts.sentiment_trend);
        }

        const aiStatus = data.ai_status;
        let aiText = String(data.ai_analysis || "").trim();
        const aiContent = document.getElementById("aiContent");
        if (aiContent) {
            if (aiStatus === "running") {
                if (aiText) {
                    aiText = aiText.replace(/\n{3,}/g, "\n\n");
                    aiContent.innerHTML = Charts.enhanceClickableAnalysis(UI.renderSafeMarkdown(aiText));
                }
                streamAiAnalysis(data.id, (data.params && (data.params.q || data.params.keyword)) || "");
            } else if (aiText && (aiStatus === "done" || aiText.length > 20)) {
                aiText = aiText.replace(/\n{3,}/g, "\n\n");
                aiContent.innerHTML = Charts.enhanceClickableAnalysis(UI.renderSafeMarkdown(aiText));
            } else {
                streamAiAnalysis(data.id, (data.params && (data.params.q || data.params.keyword)) || "");
            }
        }

        const initialTopNews = Array.isArray(data.top_news) ? data.top_news : [];
        renderNewsList(initialTopNews, { category: "all", hasMore: initialTopNews.length >= HOT_NEWS_FETCH_SIZE });
        updateInfoCard(data, mode);
    }

    function updateInfoCard(data, mode) {
        const card = document.getElementById("reportInfoCard");
        const titleEl = document.getElementById("infoTitle");
        const timeEl = document.getElementById("infoTime");
        const descEl = document.getElementById("infoDesc");
        const backBtn = document.getElementById("btnBackToGlobal");
        if (card) card.classList.remove("is-hidden");

        const keyword = (document.getElementById("keyword")?.value || "").trim();
        let catText = "所有领域";
        let srcText = "所有来源";

        if (data.params) {
            if (data.params.category && data.params.category !== "all") {
                const cats = String(data.params.category).split(",");
                catText = cats.length > 3 ? ("选中 " + cats.length + " 个领域") : data.params.category;
            }
            if (data.params.source && data.params.source !== "all") {
                const srcs = String(data.params.source).split(",");
                srcText = srcs.length > 3 ? ("选中 " + srcs.length + " 个来源") : data.params.source;
            }
        }

        if (mode === "keyword") {
            let actionsHtml = '<button class="btn-reanalyze" type="button" data-action="re-analyze">重新分析</button>';
            if (IS_ADMIN) {
                actionsHtml += ' <button class="btn-reanalyze danger" type="button" data-action="delete-current-report">删除</button>';
            }
            if (titleEl) {
                titleEl.innerHTML = '关键词分析: <span class="report-keyword-highlight">' + UI.escapeHtml(keyword) + "</span> " + actionsHtml;
            }
            if (backBtn) backBtn.classList.remove("is-hidden");
        } else {
            const typeMap = { daily: "日报", weekly: "周报", monthly: "月报" };
            const toYYMMDD = function (d) { return typeof d === "string" && d.length >= 10 ? d.slice(2, 10) : ""; };
            const toYYMM = function (d) { return typeof d === "string" && d.length >= 7 ? d.slice(2, 7) : ""; };
            const tr = data && data.summary ? data.summary.time_range : "-";
            const parts = String(tr || "").replace(/至/g, "~").split("~").map(function (x) { return x.trim(); }).filter(Boolean);
            const label = typeMap[data.period] || "报告";
            let formatted = label;
            if (parts.length >= 1) {
                const startP = parts[0];
                const endP = parts[parts.length - 1];
                if (data.period === "daily") formatted = label + " " + toYYMMDD(endP);
                else if (data.period === "weekly") formatted = label + " " + toYYMMDD(startP) + "~" + toYYMMDD(endP);
                else if (data.period === "monthly") formatted = label + " " + toYYMM(endP);
            }
            if (titleEl) titleEl.textContent = formatted;
            if (backBtn) backBtn.classList.add("is-hidden");
        }

        if (timeEl) timeEl.textContent = "时间范围: " + ((data.summary && data.summary.time_range) || "-");
        if (descEl) descEl.textContent = "分析维度: " + catText + " | " + srcText;
    }

    function restoreFilters(p) {
        if (!p) return;
        if (p.keyword && document.getElementById("keyword")) document.getElementById("keyword").value = p.keyword;
        if ((p.start_date || p.start) && startDateInput) startDateInput.value = p.start_date || p.start;
        if ((p.end_date || p.end) && endDateInput) endDateInput.value = p.end_date || p.end;
        if (p.limit && document.getElementById("limitSelect")) document.getElementById("limitSelect").value = p.limit;

        const setChecks = function (cls, allId, valStr) {
            const allCb = document.getElementById(allId);
            const cbs = document.querySelectorAll("." + cls);
            if (!valStr || valStr === "all") {
                if (allCb) allCb.checked = true;
                cbs.forEach(function (cb) { cb.checked = true; });
            } else {
                if (allCb) allCb.checked = false;
                const vals = String(valStr).split(",");
                cbs.forEach(function (cb) { cb.checked = vals.includes(cb.value); });
            }
        };
        setChecks("cat-cb", "cat-all", p.category);
        setChecks("src-cb", "src-all", p.source);
        setChecks("reg-cb", "reg-all", p.region);
        updateGroupTriggerText("cat-cb", "domainTriggerText", "领域");
        updateGroupTriggerText("src-cb", "sourceTriggerText", "来源");
        updateGroupTriggerText("reg-cb", "regionTriggerText", "地区");
    }

    async function deleteCurrentReport(triggerBtn) {
        if (!IS_ADMIN) {
            alert("仅登录后才可删除报告");
            return;
        }
        const keyword = (document.getElementById("keyword")?.value || "").trim();
        if (!currentReportId) {
            alert("当前报告尚未缓存，无法删除");
            return;
        }
        if (!confirm("确定要删除当前报告吗？此操作不可恢复。")) return;

        return UI.withBusyButton(triggerBtn, async function () {
            try {
                const resp = await fetch("/api/report/cache/" + encodeURIComponent(currentReportId), { method: "DELETE" });
                if (!resp.ok) {
                    const err = await resp.json().catch(function () { return {}; });
                    throw new Error(err.detail || ("删除失败 (" + resp.status + ")"));
                }
                currentReportId = null;
                await Promise.all([loadHistoryList(keyword), loadRecentReports()]);
                if (keyword) {
                    const res = await fetch("/api/report/history?keyword=" + encodeURIComponent(keyword) + "&limit=1");
                    const history = await res.json();
                    if (Array.isArray(history) && history.length > 0) {
                        await loadHistoryReport(history[0].id, keyword);
                        return;
                    }
                }
                await loadDefaultReport();
            } catch (e) {
                alert("删除失败: " + ((e && e.message) || e));
            }
        }, "删除中...");
    }

    function renderSummaryHtml(summary, id) {
        const newsId = Number(id || 0);
        if (!summary) {
            return '<div class="summary-placeholder"><span>暂无摘要</span>' +
                '<button class="btn-link" type="button" data-action="generate-summary" data-news-id="' + newsId + '">生成摘要</button></div>';
        }
        const safeHtml = UI.sanitizeHtml(summary);
        const textLength = UI.extractPlainText(safeHtml).length;
        if (textLength <= 300) {
            return safeHtml + ' <button class="btn-regen" type="button" data-action="generate-summary" data-news-id="' + newsId + '">重新生成</button>';
        }
        return '<div id="summary-content-' + newsId + '" class="summary-content collapsed">' + safeHtml + "</div>" +
            '<button id="btn-expand-' + newsId + '" class="btn-link" type="button" data-action="toggle-summary" data-news-id="' + newsId + '" data-expand="true">查看全部</button>' +
            '<button id="btn-collapse-' + newsId + '" class="btn-link is-hidden" type="button" data-action="toggle-summary" data-news-id="' + newsId + '" data-expand="false">收起</button>' +
            '<button class="btn-regen" type="button" data-action="generate-summary" data-news-id="' + newsId + '">重新生成</button>';
    }

    function toggleSummary(id, showFull) {
        const content = document.getElementById("summary-content-" + id);
        const btnExpand = document.getElementById("btn-expand-" + id);
        const btnCollapse = document.getElementById("btn-collapse-" + id);
        if (!content || !btnExpand || !btnCollapse) return;
        content.classList.toggle("collapsed", !showFull);
        btnExpand.classList.toggle("is-hidden", showFull);
        btnCollapse.classList.toggle("is-hidden", !showFull);
        if (!showFull) {
            const card = content.closest(".news-card");
            if (card) window.scrollTo({ top: card.getBoundingClientRect().top + window.scrollY - 80, behavior: "smooth" });
        }
    }

    async function genSummary(id) {
        const newsId = Number(id || 0);
        if (!newsId || isGeneratingSummary) return;
        const box = document.getElementById("summary-" + newsId);
        if (!box) return;

        isGeneratingSummary = true;
        const originalContent = box.innerHTML;
        const regenBtn = box.querySelector(".btn-regen");
        if (regenBtn) regenBtn.textContent = "生成中...";
        else box.innerHTML = '<span class="summary-loading">正在生成摘要...</span>';

        try {
            const res = await fetch("/api/generate_summary/" + newsId, { method: "POST" });
            const data = await res.json().catch(function () { return {}; });
            if (!res.ok) throw new Error(data.detail || ("HTTP " + res.status));
            if (!data.summary) throw new Error("Empty summary");
            box.innerHTML = renderSummaryHtml(data.summary, newsId);
            const item = hotNewsState.items.find(function (i) { return Number(i.id) === newsId; });
            if (item) item.summary = data.summary;
        } catch (err) {
            alert("生成失败：" + ((err && err.message) || "请稍后重试"));
            box.innerHTML = originalContent;
        } finally {
            isGeneratingSummary = false;
        }
    }

    function formatReportNewsCardTime(timeValue) {
        if (!timeValue) return "-";
        const date = new Date(timeValue);
        if (Number.isNaN(date.getTime())) return "-";
        return (date.getMonth() + 1) + "/" + date.getDate() + " " +
            String(date.getHours()).padStart(2, "0") + ":" + String(date.getMinutes()).padStart(2, "0");
    }

    function renderNewsCard(news, index) {
        const card = document.createElement("div");
        card.className = "news-card";
        card.style.setProperty("--card-index", String(index));

        const newsId = Number(news.id || 0);
        const sentiment = String(news.sentiment_label || news.sentiment || "中立").trim();
        const sClass = UI.sentimentClass(sentiment);
        const heatValue = Number(news.heat || 0);
        const heat = Number.isFinite(heatValue) ? heatValue.toFixed(1) : "0.0";
        const timeStr = formatReportNewsCardTime(news.time || news.created_at);

        card.innerHTML =
            '<div class="card-body"><div class="content">' +
                '<div class="news-head">' +
                    '<button class="news-title news-title-btn" type="button" data-action="open-news-detail" data-news-id="' + newsId + '">' + UI.escapeHtml(news.title || "(无标题)") + "</button>" +
                "</div>" +
                '<div class="meta-row news-meta-row">' +
                    '<div class="meta-left">' +
                        '<span class="news-meta-item meta-category">' + UI.escapeHtml(news.category || "其他") + "</span>" +
                        '<span class="news-meta-item meta-heat">热度 ' + heat + "</span>" +
                        '<span class="news-meta-item meta-sentiment ' + sClass + '">' +
                            UI.escapeHtml(sentiment) +
                            (news.sentiment_score !== undefined && news.sentiment_score !== null ? "：" + UI.escapeHtml(news.sentiment_score) : "") +
                        "</span>" +
                        (Array.isArray(news.sources) && news.sources.length > 1 ? '<span class="news-meta-item meta-source">来源 ' + news.sources.length + " 个</span>" : "") +
                        (news.region && news.region !== "其他" ? '<span class="news-meta-item meta-region">' + UI.escapeHtml(news.region) + "</span>" : "") +
                    "</div>" +
                    '<div class="meta-right">' +
                        '<span class="news-meta-item meta-time">' + UI.escapeHtml(timeStr) + "</span>" +
                        '<span class="news-meta-item meta-action" role="button" tabindex="0" data-action="open-news-detail" data-news-id="' + newsId + '">详情</span>' +
                    "</div>" +
                "</div>" +
                '<div class="summary-box" id="summary-' + newsId + '">' + renderSummaryHtml(news.summary, newsId) + "</div>" +
            "</div></div>";
        return card;
    }

    function resetHotNewsObserver() {
        if (hotNewsState.observer) {
            hotNewsState.observer.disconnect();
            hotNewsState.observer = null;
        }
    }

    function renderHotNewsSentinel() {
        const paginationContainer = document.getElementById("newsPagination");
        if (!paginationContainer) return;
        paginationContainer.innerHTML = "";
        const loaded = Math.min(hotNewsState.rendered, hotNewsState.items.length);
        if (!hotNewsState.hasMore && loaded >= hotNewsState.items.length) {
            if (loaded > HOT_NEWS_BATCH_SIZE) {
                paginationContainer.innerHTML = '<div class="news-load-status">已显示全部</div>';
            }
            resetHotNewsObserver();
            return;
        }
        paginationContainer.innerHTML = '<div id="hotNewsLoadMore" class="news-load-status">' +
            (hotNewsState.loading ? "加载中..." : "继续下滑加载更多") + "</div>";
        const sentinel = document.getElementById("hotNewsLoadMore");
        if (!sentinel) return;
        resetHotNewsObserver();
        hotNewsState.observer = new IntersectionObserver(function (entries) {
            if (entries.some(function (entry) { return entry.isIntersecting; })) loadMoreHotNews();
        }, { rootMargin: "160px 0px" });
        hotNewsState.observer.observe(sentinel);
    }

    function appendHotNewsItems(count) {
        const container = document.getElementById("hotNewsList");
        if (!container) return;
        const nextItems = hotNewsState.items.slice(hotNewsState.rendered, hotNewsState.rendered + count);
        const frag = document.createDocumentFragment();
        nextItems.forEach(function (news, index) {
            frag.appendChild(renderNewsCard(news, hotNewsState.rendered + index));
        });
        container.appendChild(frag);
        hotNewsState.rendered += nextItems.length;
        renderHotNewsSentinel();
    }

    async function fetchMoreHotNews() {
        if (hotNewsState.loading || !hotNewsState.hasMore) return;
        hotNewsState.loading = true;
        renderHotNewsSentinel();
        try {
            const p = window.currentReportParams || {};
            const keyword = (document.getElementById("keyword")?.value || "").trim();
            const params = new URLSearchParams({
                type: "list",
                q: p.keyword || keyword,
                start_date: p.start_date || (startDateInput ? startDateInput.value : ""),
                end_date: p.end_date || (endDateInput ? endDateInput.value : ""),
                category: normalFilterValue(hotNewsState.category) || normalFilterValue(p.category) || getCheckedValues("cat-cb", "cat-all"),
                region: normalFilterValue(p.region) || getCheckedValues("reg-cb", "reg-all"),
                source: normalFilterValue(p.source) || getCheckedValues("src-cb", "src-all"),
                limit: String(HOT_NEWS_FETCH_SIZE),
                offset: String(hotNewsState.offset)
            });
            const res = await fetch("/api/report/chart-data?" + params.toString());
            if (!res.ok) throw new Error("热门舆情加载失败");
            const data = await res.json();
            const moreItems = Array.isArray(data) ? data : [];
            const seen = new Set(hotNewsState.items.map(function (item) { return Number(item.id || 0); }));
            moreItems.forEach(function (item) {
                const id = Number(item.id || 0);
                if (id && !seen.has(id)) {
                    seen.add(id);
                    hotNewsState.items.push(item);
                }
            });
            hotNewsState.offset += moreItems.length;
            hotNewsState.hasMore = moreItems.length >= HOT_NEWS_FETCH_SIZE;
        } catch (e) {
            console.error("Load more hot news failed", e);
            hotNewsState.hasMore = false;
        } finally {
            hotNewsState.loading = false;
        }
    }

    async function loadMoreHotNews() {
        if (hotNewsState.rendered < hotNewsState.items.length) {
            appendHotNewsItems(HOT_NEWS_BATCH_SIZE);
            return;
        }
        if (hotNewsState.hasMore) {
            await fetchMoreHotNews();
            appendHotNewsItems(HOT_NEWS_BATCH_SIZE);
            return;
        }
        renderHotNewsSentinel();
    }

    function renderNewsList(newsList, options) {
        const opts = options || {};
        const container = document.getElementById("hotNewsList");
        const paginationContainer = document.getElementById("newsPagination");
        if (paginationContainer) paginationContainer.innerHTML = "";
        if (!container) return;

        container.innerHTML = "";
        resetHotNewsObserver();

        if (!newsList || !newsList.length) {
            container.innerHTML = '<div class="center-empty">暂无热门舆情数据</div>';
            return;
        }
        const items = Array.isArray(newsList) ? newsList : [];
        hotNewsState = {
            items: items,
            rendered: 0,
            offset: items.length,
            hasMore: Boolean(opts.hasMore),
            loading: false,
            category: opts.category || "all",
            observer: null
        };
        appendHotNewsItems(HOT_NEWS_BATCH_SIZE);
    }

    function bindStaticEvents() {
        document.getElementById("openSettingsBtn")?.addEventListener("click", openSettingsModal);
        document.getElementById("btnBackToGlobal")?.addEventListener("click", loadDefaultReport);
        document.getElementById("historySidebarClose")?.addEventListener("click", toggleHistorySidebar);
        document.getElementById("closeSettingsBtn")?.addEventListener("click", closeSettingsModal);
        document.getElementById("cancelSettingsBtn")?.addEventListener("click", closeSettingsModal);
        document.getElementById("hideBackgroundNotificationBtn")?.addEventListener("click", hideBackgroundNotification);

        const confirmBtn = document.getElementById("confirmGenerateBtn");
        if (confirmBtn) {
            confirmBtn.addEventListener("click", function () {
                UI.withBusyButton(confirmBtn, async function () {
                    closeSettingsModal();
                    await generateReport(true);
                }, "提交中...");
            });
        }

        const keywordInput = document.getElementById("keyword");
        if (keywordInput) {
            keywordInput.addEventListener("keydown", function (e) {
                if (e.key === "Enter") {
                    e.preventDefault();
                    openSettingsModal();
                }
            });
        }

        const settingsModal = document.getElementById("settingsModal");
        if (settingsModal) {
            settingsModal.addEventListener("click", function (e) {
                if (e.target === settingsModal) closeSettingsModal();
            });
        }

        document.querySelectorAll(".chart-filter[data-chart-type]").forEach(function (select) {
            select.addEventListener("change", function () { updateChart(select.dataset.chartType, select.value); });
        });
        document.querySelectorAll("[data-select-trigger]").forEach(function (trigger) {
            trigger.addEventListener("click", function () { toggleSelect(trigger); });
        });

        document.getElementById("cat-all")?.addEventListener("change", function (e) { toggleGroupAll("cat-cb", e.currentTarget.checked, "domainTriggerText", "领域"); });
        document.getElementById("reg-all")?.addEventListener("change", function (e) { toggleGroupAll("reg-cb", e.currentTarget.checked, "regionTriggerText", "地区"); });
        document.getElementById("src-all")?.addEventListener("change", function (e) { toggleGroupAll("src-cb", e.currentTarget.checked, "sourceTriggerText", "来源"); });

        document.addEventListener("change", function (event) {
            const target = event.target;
            if (target.classList.contains("cat-cb")) checkGroupState("cat-cb", "cat-all", "domainTriggerText", "领域");
            else if (target.classList.contains("src-cb")) checkGroupState("src-cb", "src-all", "sourceTriggerText", "来源");
            else if (target.classList.contains("reg-cb")) checkGroupState("reg-cb", "reg-all", "regionTriggerText", "地区");
        });

        document.addEventListener("click", function (e) {
            document.querySelectorAll(".custom-select").forEach(function (select) {
                if (!select.contains(e.target)) {
                    const opts = select.querySelector(".select-options");
                    if (opts) opts.classList.remove("show");
                }
            });

            const termEl = e.target.closest(".report-clickable-term");
            if (termEl) {
                e.preventDefault();
                termModal.open(termEl.dataset.term || termEl.textContent);
                return;
            }

            const actionEl = e.target.closest("[data-action]");
            if (!actionEl) return;
            const action = actionEl.dataset.action;
            if (action === "generate-summary") genSummary(Number(actionEl.dataset.newsId || 0));
            else if (action === "toggle-summary") toggleSummary(Number(actionEl.dataset.newsId || 0), actionEl.dataset.expand === "true");
            else if (action === "open-news-detail") newsModal.open(Number(actionEl.dataset.newsId || 0), { replace: actionEl.dataset.replace === "true" });
            else if (action === "re-analyze") {
                if (window.currentReportParams) restoreFilters(window.currentReportParams);
                openSettingsModal();
            } else if (action === "delete-current-report") {
                deleteCurrentReport(actionEl);
            }
        });

        // 逐层响应 ESC：按实际 z-index 层级优先关闭最顶层弹窗或历史侧栏。
        document.addEventListener("keydown", function (e) {
            if (e.key === "Escape") {
                const newsEl = document.getElementById("newsDetailModal");
                const newsStacked = Boolean(newsEl && newsEl.classList.contains("stacked"));
                if (newsModal.isOpen() && newsStacked) newsModal.close();
                else if (termModal.isOpen()) termModal.close();
                else if (newsModal.isOpen()) newsModal.close();
                else if (settingsModal && settingsModal.classList.contains("show")) closeSettingsModal();
                else {
                    const sb = document.getElementById("historySidebar");
                    if (sb && sb.classList.contains("show")) sb.classList.remove("show");
                }
                return;
            }
            if (e.key === "Enter" || e.key === " ") {
                const termEl = e.target.closest(".report-clickable-term");
                if (termEl) {
                    e.preventDefault();
                    termModal.open(termEl.dataset.term || termEl.textContent);
                }
            }
        });

        window.addEventListener("pagehide", function () {
            stopPolling();
            abortCurrentStream();
            if (historyListAbort) historyListAbort.abort();
            if (reportLoadAbort) reportLoadAbort.abort();
            resetHotNewsObserver();
        });
    }

    window.addEventListener("DOMContentLoaded", function () {
        populateFilters();
        populateSourceOptions();
        populateRegionOptions();
        loadRecentReports();
        bindStaticEvents();

        const params = new URLSearchParams(window.location.search);
        const initReportId = (params.get("report_id") || "").trim();
        const initKeyword = (params.get("q") || "").trim();
        if (initReportId) {
            loadHistoryReport(initReportId, initKeyword || undefined);
        } else {
            loadDefaultReport();
        }
    });
})();
