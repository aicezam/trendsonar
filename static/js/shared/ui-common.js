// 本文件提供全站复用的前端基础工具，包括 XSS 安全转义、Markdown 渲染、日期格式化、主题联动、ECharts 配色、非阻塞 Toast 以及统一 Confirm/Prompt 弹窗。
(function (global) {
    "use strict";

    const BLOCKED_IMG_HOSTS = ["ops.xhyun.news.cn", "bucket-cb-yunqiao"];
    const TS_CHART_COLORS = ["#10b981", "#3b82f6", "#f59e0b", "#ef4444", "#8b5cf6", "#14b8a6", "#64748b"];
    const TS_HEAT_COLOR = "#f59e0b";
    const TS_COUNT_COLOR = "#3b82f6";
    const TERM_TONE_COLORS = {
        entity: { main: "#3b82f6", soft: "rgba(59, 130, 246, 0.16)", stroke: "rgba(59, 130, 246, 0.36)" },
        negative: { main: "#ef4444", soft: "rgba(239, 68, 68, 0.16)", stroke: "rgba(239, 68, 68, 0.36)" },
        positive: { main: "#10b981", soft: "rgba(16, 185, 129, 0.16)", stroke: "rgba(16, 185, 129, 0.36)" }
    };

    let purifyHookRegistered = false;

    function ensurePurifyHooks() {
        if (purifyHookRegistered || !global.DOMPurify) return;
        purifyHookRegistered = true;
        global.DOMPurify.addHook("afterSanitizeAttributes", function (node) {
            if (!node || !node.tagName) return;
            const tag = node.tagName.toUpperCase();
            if (tag === "A") {
                const href = node.getAttribute("href") || "";
                const safeHref = safeExternalUrl(href, { allowRelative: true });
                if (!safeHref) {
                    node.removeAttribute("href");
                } else {
                    node.setAttribute("href", safeHref);
                    if (/^https?:\/\//i.test(safeHref)) {
                        node.setAttribute("target", "_blank");
                        node.setAttribute("rel", "noopener noreferrer");
                    }
                }
            }
            if (tag === "IMG") {
                const src = node.getAttribute("src") || "";
                const safeSrc = safeExternalUrl(src, { allowRelative: true });
                if (!safeSrc || BLOCKED_IMG_HOSTS.some(function (h) { return safeSrc.includes(h); })) {
                    node.remove();
                } else {
                    node.setAttribute("src", safeSrc);
                    node.setAttribute("loading", "lazy");
                    node.setAttribute("referrerpolicy", "no-referrer");
                }
            }
        });
    }

    function escapeHtml(text) {
        return String(text === null || text === undefined ? "" : text)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function escapeRegExp(text) {
        return String(text || "").replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    }

    function safeExternalUrl(url, options) {
        const opts = options || {};
        const raw = typeof url === "string" ? url.trim() : "";
        if (!raw || raw === "#" || raw.startsWith("#")) return "";
        if (opts.allowRelative && raw.startsWith("/") && !raw.startsWith("//")) {
            return raw;
        }
        const candidate = raw.startsWith("www.") ? "https://" + raw : raw;
        try {
            const parsed = new URL(candidate, global.location.origin);
            if (parsed.protocol === "http:" || parsed.protocol === "https:") {
                return parsed.href;
            }
            return "";
        } catch (e) {
            return "";
        }
    }

    function sanitizeHtml(html) {
        const raw = String(html || "");
        if (!raw) return "";
        ensurePurifyHooks();
        if (global.DOMPurify) {
            return global.DOMPurify.sanitize(raw, {
                USE_PROFILES: { html: true },
                FORBID_TAGS: ["style", "script", "iframe", "object", "embed", "form", "input", "textarea", "select"],
                FORBID_ATTR: ["onerror", "onload", "onclick", "onmouseover", "style"]
            });
        }
        return escapeHtml(raw).replace(/\n/g, "<br>");
    }

    function renderSafeMarkdown(markdownText) {
        const raw = String(markdownText || "");
        if (!raw.trim()) return "";
        const parsed = global.marked && typeof global.marked.parse === "function"
            ? global.marked.parse(raw)
            : escapeHtml(raw).replace(/\n/g, "<br>");
        return sanitizeHtml(parsed);
    }

    function extractPlainText(safeHtml) {
        if (!safeHtml) return "";
        try {
            const doc = new DOMParser().parseFromString(safeHtml, "text/html");
            return (doc.body && doc.body.textContent) ? doc.body.textContent : "";
        } catch (e) {
            return String(safeHtml).replace(/<[^>]+>/g, "");
        }
    }

    function formatLocalDate(date) {
        const d = date instanceof Date ? date : new Date();
        const pad = function (n) { return String(n).padStart(2, "0"); };
        return d.getFullYear() + "-" + pad(d.getMonth() + 1) + "-" + pad(d.getDate());
    }

    function sentimentClass(label) {
        const v = String(label || "").trim();
        if (v === "正面") return "sent-pos";
        if (v === "负面") return "sent-neg";
        return "sent-neu";
    }

    function debounce(fn, delay) {
        let timer = null;
        const wait = typeof delay === "number" ? delay : 150;
        return function () {
            const ctx = this;
            const args = arguments;
            if (timer) clearTimeout(timer);
            timer = setTimeout(function () {
                timer = null;
                fn.apply(ctx, args);
            }, wait);
        };
    }

    async function withBusyButton(btn, asyncFn, loadingText) {
        if (!btn) return asyncFn();
        if (btn.dataset.busy === "true") return;
        btn.dataset.busy = "true";
        const prevDisabled = btn.disabled;
        const prevText = btn.textContent;
        btn.disabled = true;
        btn.setAttribute("aria-busy", "true");
        if (loadingText) btn.textContent = loadingText;
        try {
            return await asyncFn();
        } finally {
            btn.dataset.busy = "false";
            btn.disabled = prevDisabled;
            btn.removeAttribute("aria-busy");
            if (loadingText) btn.textContent = prevText;
        }
    }

    /**
     * 输入: 无
     * 输出: 当前主题对应的图表语义色对象
     * 作用: 让所有 ECharts 实例实时适配浅色/深色模式，消除硬编码浅色坐标轴和白底 Tooltip。
     */
    function getChartTheme() {
        const isDark = document.documentElement.dataset.theme === "dark";
        const style = global.getComputedStyle ? global.getComputedStyle(document.documentElement) : null;
        const readVar = function (name, fallback) {
            const val = style ? style.getPropertyValue(name).trim() : "";
            return val || fallback;
        };
        return {
            isDark: isDark,
            axisColor: readVar("--chart-axis", isDark ? "#9cb3aa" : "#64748b"),
            gridColor: readVar("--chart-grid", isDark ? "rgba(183, 210, 199, 0.14)" : "rgba(148, 163, 184, 0.22)"),
            textColor: readVar("--chart-text", isDark ? "#d7e7e0" : "#334155"),
            tooltipBg: readVar("--chart-tooltip-bg", isDark ? "rgba(14, 31, 27, 0.96)" : "rgba(255, 255, 255, 0.96)"),
            tooltipBorder: readVar("--chart-tooltip-border", isDark ? "rgba(183, 210, 199, 0.2)" : "rgba(15, 23, 42, 0.12)"),
            pieBorder: readVar("--chart-pie-border", isDark ? "#0e1f1b" : "#ffffff"),
            edgeColor: isDark ? "rgba(183, 210, 199, 0.35)" : "rgba(148, 163, 184, 0.48)",
            edgeEmphasisColor: isDark ? "rgba(238, 252, 247, 0.72)" : "rgba(71, 85, 105, 0.72)"
        };
    }

    /**
     * 输入: 主题变化回调 `fn(theme)`
     * 输出: 取消监听函数
     * 作用: 统一订阅全站深浅色切换事件，便于图表与画布即时重绘。
     */
    function onThemeChange(fn) {
        if (typeof fn !== "function") return function () {};
        const handler = function (event) {
            fn((event && event.detail && event.detail.theme) || document.documentElement.dataset.theme || "light");
        };
        global.addEventListener("ts:themechange", handler);
        return function () { global.removeEventListener("ts:themechange", handler); };
    }

    /**
     * 输入: 提示文案、类型(`info|success|warn|error`)与展示时长(毫秒)
     * 输出: 无
     * 作用: 提供非阻塞全站通知，替代破坏阅读体验的原生 `window.alert`。
     */
    function showToast(message, type, duration) {
        const text = String(message || "").trim();
        if (!text) return;
        let stack = document.getElementById("tsToastStack");
        if (!stack) {
            stack = document.createElement("div");
            stack.id = "tsToastStack";
            stack.className = "ts-toast-stack";
            stack.setAttribute("role", "status");
            stack.setAttribute("aria-live", "polite");
            document.body.appendChild(stack);
        }
        const tone = ["success", "error", "warn"].includes(type) ? type : "info";
        const toast = document.createElement("div");
        toast.className = "ts-toast toast-" + tone;
        toast.innerHTML =
            '<div class="ts-toast-msg">' + escapeHtml(text) + "</div>" +
            '<button type="button" class="ts-toast-close" aria-label="关闭提示">×</button>';
        const remove = function () {
            if (toast.parentNode) toast.parentNode.removeChild(toast);
        };
        toast.querySelector(".ts-toast-close").addEventListener("click", remove);
        stack.appendChild(toast);
        while (stack.children.length > 4) {
            stack.removeChild(stack.firstChild);
        }
        const ttl = typeof duration === "number" ? duration : (tone === "error" ? 4500 : 3200);
        if (ttl > 0) global.setTimeout(remove, ttl);
    }

    /**
     * 输入: `{ title, message, confirmText, cancelText, danger }`
     * 输出: `Promise<boolean>`
     * 作用: 统一风格确认弹窗，支持 Esc 关闭与焦点自动回退，替代原生 `window.confirm`。
     */
    function showConfirm(options) {
        const opts = typeof options === "string" ? { message: options } : (options || {});
        const prevFocus = document.activeElement;
        return new Promise(function (resolve) {
            const overlay = document.createElement("div");
            overlay.className = "ts-dialog-overlay";
            overlay.setAttribute("role", "dialog");
            overlay.setAttribute("aria-modal", "true");
            overlay.innerHTML =
                '<div class="ts-dialog-panel">' +
                    '<div class="ts-dialog-head"><h3 class="ts-dialog-title">' + escapeHtml(opts.title || "请确认") + "</h3></div>" +
                    '<div class="ts-dialog-body"><p class="ts-dialog-message">' + escapeHtml(opts.message || "") + "</p></div>" +
                    '<div class="ts-dialog-foot">' +
                        '<button type="button" class="ts-dialog-btn" data-dialog-cancel>' + escapeHtml(opts.cancelText || "取消") + "</button>" +
                        '<button type="button" class="ts-dialog-btn ' + (opts.danger ? "danger" : "primary") + '" data-dialog-ok>' + escapeHtml(opts.confirmText || "确定") + "</button>" +
                    "</div>" +
                "</div>";
            const finish = function (val) {
                document.removeEventListener("keydown", onKey);
                if (overlay.parentNode) overlay.parentNode.removeChild(overlay);
                if (prevFocus && typeof prevFocus.focus === "function") {
                    try { prevFocus.focus(); } catch (e) {}
                }
                resolve(val);
            };
            const onKey = function (e) {
                if (e.key === "Escape") finish(false);
            };
            overlay.addEventListener("click", function (e) {
                if (e.target === overlay) finish(false);
            });
            overlay.querySelector("[data-dialog-cancel]").addEventListener("click", function () { finish(false); });
            const okBtn = overlay.querySelector("[data-dialog-ok]");
            okBtn.addEventListener("click", function () { finish(true); });
            document.addEventListener("keydown", onKey);
            document.body.appendChild(overlay);
            okBtn.focus();
        });
    }

    /**
     * 输入: `{ title, message, placeholder, defaultValue, confirmText, minLength }`
     * 输出: `Promise<string | null>`
     * 作用: 统一风格输入弹窗，替代多行阻塞式 `window.prompt`，支持长度校验与回车提交。
     */
    function showPrompt(options) {
        const opts = options || {};
        const prevFocus = document.activeElement;
        const minLen = Number(opts.minLength || 0);
        return new Promise(function (resolve) {
            const overlay = document.createElement("div");
            overlay.className = "ts-dialog-overlay";
            overlay.setAttribute("role", "dialog");
            overlay.setAttribute("aria-modal", "true");
            overlay.innerHTML =
                '<div class="ts-dialog-panel">' +
                    '<div class="ts-dialog-head"><h3 class="ts-dialog-title">' + escapeHtml(opts.title || "请输入") + "</h3></div>" +
                    '<div class="ts-dialog-body">' +
                        (opts.message ? '<p class="ts-dialog-message">' + escapeHtml(opts.message) + "</p>" : "") +
                        '<input type="text" class="ts-dialog-input" value="' + escapeHtml(opts.defaultValue || "") + '" placeholder="' + escapeHtml(opts.placeholder || "") + '">' +
                        '<div class="ts-dialog-error is-hidden"></div>' +
                    "</div>" +
                    '<div class="ts-dialog-foot">' +
                        '<button type="button" class="ts-dialog-btn" data-dialog-cancel>取消</button>' +
                        '<button type="button" class="ts-dialog-btn primary" data-dialog-ok>' + escapeHtml(opts.confirmText || "确定") + "</button>" +
                    "</div>" +
                "</div>";
            const input = overlay.querySelector(".ts-dialog-input");
            const errEl = overlay.querySelector(".ts-dialog-error");
            const finish = function (val) {
                document.removeEventListener("keydown", onKey);
                if (overlay.parentNode) overlay.parentNode.removeChild(overlay);
                if (prevFocus && typeof prevFocus.focus === "function") {
                    try { prevFocus.focus(); } catch (e) {}
                }
                resolve(val);
            };
            const submit = function () {
                const value = String(input.value || "").trim();
                if (minLen > 0 && value.length < minLen) {
                    errEl.textContent = "输入内容不能少于 " + minLen + " 个字符";
                    errEl.classList.remove("is-hidden");
                    input.focus();
                    return;
                }
                finish(value);
            };
            const onKey = function (e) {
                if (e.key === "Escape") finish(null);
            };
            input.addEventListener("keydown", function (e) {
                if (e.key === "Enter") {
                    e.preventDefault();
                    submit();
                }
            });
            overlay.addEventListener("click", function (e) {
                if (e.target === overlay) finish(null);
            });
            overlay.querySelector("[data-dialog-cancel]").addEventListener("click", function () { finish(null); });
            overlay.querySelector("[data-dialog-ok]").addEventListener("click", submit);
            document.addEventListener("keydown", onKey);
            document.body.appendChild(overlay);
            input.focus();
            input.select();
        });
    }

    function getTermTone(word) {
        const name = String(typeof word === "string" ? word : (word && word.name) || "").trim();
        const rawType = String(
            typeof word === "object" && word
                ? (word.type || word.category || word.tag_type || word.sentiment || "")
                : ""
        ).toLowerCase();
        const positiveHints = ["正面", "积极", "利好", "上涨", "增长", "创新", "高质量发展", "成功", "突破", "优秀", "复苏", "合作"];
        const negativeHints = ["负面", "消极", "利空", "下跌", "受伤", "死亡", "事故", "关税", "火灾", "诈骗", "冲突", "风险", "危机", "制裁", "爆炸", "违法"];

        if (rawType.includes("negative") || rawType.includes("负")) return "negative";
        if (rawType.includes("positive") || rawType.includes("正")) return "positive";
        if (negativeHints.some(function (t) { return name.includes(t); })) return "negative";
        if (positiveHints.some(function (t) { return name.includes(t); })) return "positive";
        return "entity";
    }

    function buildCooccurrenceSymbol(tone) {
        const palette = TERM_TONE_COLORS[tone] || TERM_TONE_COLORS.entity;
        const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64">'
            + '<circle cx="32" cy="32" r="28" fill="' + palette.soft + '" stroke="' + palette.stroke + '" stroke-width="2"/>'
            + '<circle cx="32" cy="32" r="6" fill="' + palette.main + '"/>'
            + "</svg>";
        return "image://data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
    }

    function styleCooccurrenceNodes(nodes) {
        return (nodes || []).map(function (node) {
            const tone = getTermTone(node);
            const palette = TERM_TONE_COLORS[tone] || TERM_TONE_COLORS.entity;
            const rawSize = Number(node.symbolSize || node.value || 32);
            const symbolSize = Math.max(26, Math.min(58, rawSize));
            return Object.assign({}, node, {
                symbol: buildCooccurrenceSymbol(tone),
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

    global.TrendSonarUI = {
        TS_CHART_COLORS: TS_CHART_COLORS,
        TS_HEAT_COLOR: TS_HEAT_COLOR,
        TS_COUNT_COLOR: TS_COUNT_COLOR,
        TERM_TONE_COLORS: TERM_TONE_COLORS,
        escapeHtml: escapeHtml,
        escapeRegExp: escapeRegExp,
        safeExternalUrl: safeExternalUrl,
        sanitizeHtml: sanitizeHtml,
        renderSafeMarkdown: renderSafeMarkdown,
        extractPlainText: extractPlainText,
        formatLocalDate: formatLocalDate,
        sentimentClass: sentimentClass,
        debounce: debounce,
        withBusyButton: withBusyButton,
        getChartTheme: getChartTheme,
        onThemeChange: onThemeChange,
        showToast: showToast,
        showConfirm: showConfirm,
        showPrompt: showPrompt,
        getTermTone: getTermTone,
        buildCooccurrenceSymbol: buildCooccurrenceSymbol,
        styleCooccurrenceNodes: styleCooccurrenceNodes
    };
})(window);
