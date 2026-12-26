// 本文件承载管理后台的彩色终端日志模块（实时/历史、级别过滤、正倒序阅读）与后台任务状态告警轮询（每 5 秒检查）。
(function (global) {
    "use strict";

    const UI = global.TrendSonarUI;
    const LOG_PAGE_SIZE = 200;

    /**
     * 输入: `{ setStatus, onOpenConfig, isLogsTabActive }`
     * 输出: 日志与任务状态控制器 `{ activateLogsTab, deactivateLogsTab, startTaskPolling, stopAll }`
     * 作用: 解耦 admin.js 的日志渲染与任务报错检测逻辑，使后台发生错误暂停时可实时展示告警并支持一键跳转修复或手动重试。
     */
    function createAdminLogsController(deps) {
        const setStatus = deps && typeof deps.setStatus === "function" ? deps.setStatus : function () {};
        const onOpenConfig = deps && typeof deps.onOpenConfig === "function" ? deps.onOpenConfig : function () {};
        const isLogsTabActive = deps && typeof deps.isLogsTabActive === "function" ? deps.isLogsTabActive : function () { return false; };

        let fullLogLines = [];
        let renderedLimit = LOG_PAGE_SIZE;
        let activeLogLevel = "INFO";
        let logNewestFirst = true;
        let baseLogsHintText = "日志目录: logs";
        let logsTimer = null;
        let taskPollTimer = null;

        function setLogsHint(text) {
            baseLogsHintText = text || "日志目录: logs";
            const el = document.getElementById("logsRetentionInfo");
            if (el) el.textContent = baseLogsHintText;
        }

        function getSelectedLogSource() {
            const sel = document.getElementById("logSourceSelect");
            return (sel?.value || "realtime").trim() || "realtime";
        }

        function updateLogsToolbarState() {
            const clearBtn = document.getElementById("clearLogsBtn");
            if (clearBtn) clearBtn.disabled = getSelectedLogSource() !== "realtime";
        }

        function stopLogsPolling() {
            if (logsTimer) {
                clearInterval(logsTimer);
                logsTimer = null;
            }
        }

        function classifyLogLine(line) {
            const upper = String(line || "").toUpperCase();
            if (upper.includes(" - ERROR - ") || upper.includes("EXCEPTION") || upper.includes("ERROR:") || upper.startsWith("TRACEBACK")) return "is-error";
            if (upper.includes(" - WARNING - ") || upper.includes("WARN:")) return "is-warn";
            if (/^\s+(File "|return |await |raise |\^+|~+)/.test(line)) return "is-trace";
            return "is-info";
        }

        function getFilteredLogLines() {
            const ordered = logNewestFirst ? fullLogLines.slice().reverse() : fullLogLines;
            const kw = String(document.getElementById("logSearchInput")?.value || "").trim().toLowerCase();
            if (activeLogLevel === "ALL" && !kw) return ordered;
            return ordered.filter(function (line) {
                const text = String(line || "");
                if (activeLogLevel !== "ALL" && !text.toUpperCase().includes(activeLogLevel)) return false;
                if (kw && !text.toLowerCase().includes(kw)) return false;
                return true;
            });
        }

        function renderLogs() {
            const logEl = document.getElementById("logViewer");
            if (!logEl) return;

            const follow = Boolean(document.getElementById("logFollowLatest")?.checked);
            const filtered = getFilteredLogLines();
            const slice = logNewestFirst ? filtered.slice(0, renderedLimit) : filtered.slice(-renderedLimit);
            const metaEl = document.getElementById("logsRetentionInfo");
            if (metaEl) metaEl.textContent = baseLogsHintText + " · 当前显示 " + slice.length + "/" + filtered.length + " 行";

            if (!slice.length) {
                logEl.innerHTML = '<div class="log-empty">当前过滤条件下暂无日志</div>';
                return;
            }
            logEl.innerHTML = slice.map(function (line) {
                return '<div class="log-line ' + classifyLogLine(line) + '">' + UI.escapeHtml(line) + "</div>";
            }).join("");

            if (follow) {
                logEl.scrollTop = logNewestFirst ? 0 : logEl.scrollHeight;
            }
        }

        async function refreshLogFiles(preserveSelection) {
            const sel = document.getElementById("logSourceSelect");
            if (!sel) return;
            const prev = preserveSelection ? getSelectedLogSource() : "realtime";
            const resp = await fetch("/api/admin/log_files", { method: "GET", cache: "no-store" });
            const data = await resp.json().catch(function () { return {}; });
            const files = Array.isArray(data.files) ? data.files : [];
            const retentionDays = data.retention_days || 3;
            setLogsHint("目录: logs · 保留 " + retentionDays + " 天");

            sel.innerHTML = "";
            const optRealtime = document.createElement("option");
            optRealtime.value = "realtime";
            optRealtime.textContent = "实时（内存）";
            sel.appendChild(optRealtime);

            files.forEach(function (f) {
                const name = (f && f.name) ? String(f.name) : "";
                if (!name) return;
                const opt = document.createElement("option");
                opt.value = name;
                opt.textContent = name;
                sel.appendChild(opt);
            });

            const candidates = Array.from(sel.options).map(function (o) { return o.value; });
            if (candidates.includes(prev)) sel.value = prev;
            else if (files.length > 0) sel.value = String(files[0].name);
            else sel.value = "realtime";
            updateLogsToolbarState();
        }

        async function fetchRealtimeLogs() {
            const logEl = document.getElementById("logViewer");
            if (!logEl) return;
            const resp = await fetch("/api/admin/logs", { method: "GET", cache: "no-store" });
            if (!resp.ok) {
                logEl.innerHTML = '<div class="log-empty">日志加载失败（可能未登录或服务异常）</div>';
                return;
            }
            const data = await resp.json().catch(function () { return {}; });
            const raw = data.logs || "";
            const newLines = raw ? raw.split(/\r?\n/).filter(function (l) { return l !== ""; }) : [];
            if (fullLogLines.length > 0 && newLines.length === fullLogLines.length && newLines[newLines.length - 1] === fullLogLines[fullLogLines.length - 1]) {
                return;
            }
            fullLogLines = newLines;
            renderLogs();
        }

        async function fetchLogFile(name) {
            const logEl = document.getElementById("logViewer");
            if (!logEl) return;
            const url = "/api/admin/log_file?name=" + encodeURIComponent(name) + "&tail_lines=5000";
            const resp = await fetch(url, { method: "GET", cache: "no-store" });
            if (!resp.ok) {
                const data = await resp.json().catch(function () { return {}; });
                logEl.innerHTML = '<div class="log-empty">' + UI.escapeHtml(data.detail || "日志加载失败") + "</div>";
                return;
            }
            const data = await resp.json().catch(function () { return {}; });
            const raw = data.text || "";
            const newLines = raw ? raw.split(/\r?\n/).filter(function (l) { return l !== ""; }) : [];
            renderedLimit = LOG_PAGE_SIZE;
            fullLogLines = newLines;
            const retentionDays = data.retention_days || 3;
            const total = data.total_lines || 0;
            const returned = data.returned_lines || 0;
            const suffix = data.truncated ? (" · 末尾 " + returned + "/" + total + " 行") : (" · 共 " + total + " 行");
            setLogsHint("目录: logs · 保留 " + retentionDays + " 天 · 文件: " + (data.name || name) + suffix);
            renderLogs();
        }

        async function fetchLogsBySource() {
            const source = getSelectedLogSource();
            updateLogsToolbarState();
            if (source === "realtime") await fetchRealtimeLogs();
            else await fetchLogFile(source);
        }

        async function clearLogs() {
            if (getSelectedLogSource() !== "realtime") return;
            const btn = document.getElementById("clearLogsBtn");
            return UI.withBusyButton(btn, async function () {
                try {
                    const resp = await fetch("/api/admin/logs", { method: "DELETE" });
                    if (!resp.ok) return;
                    fullLogLines = [];
                    renderedLimit = LOG_PAGE_SIZE;
                    await fetchRealtimeLogs();
                    UI.showToast("实时日志已清空", "info", 2000);
                } catch (e) {
                    setStatus(document.getElementById("adminStatus"), "清空日志失败", "error");
                }
            }, "清空中...");
        }

        function activateLogsTab() {
            stopLogsPolling();
            renderedLimit = LOG_PAGE_SIZE;
            fullLogLines = [];
            refreshLogFiles(false).then(async function () {
                if (!isLogsTabActive()) return;
                const source = getSelectedLogSource();
                if (source === "realtime") {
                    await fetchRealtimeLogs();
                    if (isLogsTabActive() && getSelectedLogSource() === "realtime") {
                        stopLogsPolling();
                        logsTimer = setInterval(fetchRealtimeLogs, 2000);
                    }
                } else {
                    await fetchLogFile(source);
                }
            });
        }

        // 每 5 秒轮询后台任务状态，若 pipeline 因错误暂停则展示醒目告警条。
        async function pollTaskStatus() {
            const alertEl = document.getElementById("adminTaskAlert");
            const msgEl = document.getElementById("adminTaskAlertMsg");
            if (!alertEl || !msgEl) return;
            try {
                const resp = await fetch("/api/admin/tasks", { method: "GET", cache: "no-store" });
                if (!resp.ok) return;
                const data = await resp.json().catch(function () { return {}; });
                const pipeline = data && data.tasks ? data.tasks.pipeline : null;
                const isFailed = Boolean(pipeline && pipeline.status === "failed" && pipeline.last_error);
                const isPausedProgress = Boolean(pipeline && typeof pipeline.progress === "string" && pipeline.progress.indexOf("报错已暂停") === 0);
                if (isFailed) {
                    msgEl.textContent = "后台定时任务已暂停：" + pipeline.last_error + "（系统每 5 秒静默检查配置恢复，不再重复循环报错）";
                    alertEl.classList.remove("is-hidden");
                } else if (isPausedProgress) {
                    msgEl.textContent = "后台定时任务已暂停：" + pipeline.progress;
                    alertEl.classList.remove("is-hidden");
                } else {
                    alertEl.classList.add("is-hidden");
                }
            } catch (e) {}
        }

        function startTaskPolling() {
            pollTaskStatus();
            if (taskPollTimer) clearInterval(taskPollTimer);
            taskPollTimer = setInterval(pollTaskStatus, 5000);
        }

        async function triggerPipelineRetry(btn) {
            return UI.withBusyButton(btn, async function () {
                try {
                    const resp = await fetch("/api/trigger_crawl", { method: "POST" });
                    const data = await resp.json().catch(function () { return {}; });
                    if (!resp.ok) throw new Error(data.detail || ("HTTP " + resp.status));
                    UI.showToast("已触发后台全流程重新执行", "success");
                    setTimeout(pollTaskStatus, 800);
                } catch (e) {
                    UI.showToast("触发失败：" + ((e && e.message) || e), "error");
                }
            }, "触发中...");
        }

        function bindEvents() {
            document.getElementById("refreshLogsBtn")?.addEventListener("click", async function () {
                await refreshLogFiles(true);
                await fetchLogsBySource();
            });
            document.getElementById("clearLogsBtn")?.addEventListener("click", clearLogs);
            document.getElementById("logSourceSelect")?.addEventListener("change", async function () {
                stopLogsPolling();
                renderedLimit = LOG_PAGE_SIZE;
                fullLogLines = [];
                const source = getSelectedLogSource();
                if (source === "realtime") {
                    await fetchRealtimeLogs();
                    if (isLogsTabActive() && getSelectedLogSource() === "realtime") {
                        logsTimer = setInterval(fetchRealtimeLogs, 2000);
                    }
                } else {
                    await fetchLogFile(source);
                }
                updateLogsToolbarState();
            });
            document.getElementById("logLevelPills")?.addEventListener("click", function (e) {
                const btn = e.target.closest("[data-level]");
                if (!btn) return;
                activeLogLevel = btn.dataset.level || "ALL";
                document.querySelectorAll("#logLevelPills .log-level-pill").forEach(function (el) {
                    el.classList.toggle("active", el === btn);
                });
                renderLogs();
            });
            document.getElementById("logOrderBtn")?.addEventListener("click", function (e) {
                logNewestFirst = !logNewestFirst;
                e.currentTarget.textContent = logNewestFirst ? "当前：最新在前" : "当前：正序阅读";
                renderLogs();
            });
            document.getElementById("logSearchInput")?.addEventListener("input", UI.debounce(renderLogs, 120));
            document.getElementById("logFollowLatest")?.addEventListener("change", renderLogs);
            document.getElementById("logViewer")?.addEventListener("scroll", function (e) {
                const logEl = e.currentTarget;
                if (logEl.scrollTop + logEl.clientHeight >= logEl.scrollHeight - 50) {
                    if (renderedLimit < fullLogLines.length) {
                        renderedLimit += LOG_PAGE_SIZE;
                        renderLogs();
                    }
                }
            });
            document.getElementById("adminAlertConfigBtn")?.addEventListener("click", onOpenConfig);
            document.getElementById("adminAlertRetryBtn")?.addEventListener("click", function (e) {
                triggerPipelineRetry(e.currentTarget);
            });
        }

        function stopAll() {
            stopLogsPolling();
            if (taskPollTimer) {
                clearInterval(taskPollTimer);
                taskPollTimer = null;
            }
        }

        bindEvents();

        return {
            activateLogsTab: activateLogsTab,
            deactivateLogsTab: stopLogsPolling,
            startTaskPolling: startTaskPolling,
            stopAll: stopAll
        };
    }

    global.TrendSonarAdminLogs = {
        create: createAdminLogsController
    };
})(window);
