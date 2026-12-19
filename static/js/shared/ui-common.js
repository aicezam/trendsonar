// 本文件提供全站复用的前端基础工具，包括 XSS 安全转义、Markdown 安全渲染、日期格式化、防连点按钮包装与词项共现样式。
(function (global) {
    "use strict";

    const BLOCKED_IMG_HOSTS = ["ops.xhyun.news.cn", "bucket-cb-yunqiao"];
    const TS_CHART_COLORS = ["#10b981", "#60a5fa", "#f59e0b", "#f87171", "#8b5cf6", "#14b8a6", "#94a3b8"];
    const TS_HEAT_COLOR = "#f59e0b";
    const TS_COUNT_COLOR = "#60a5fa";
    const TERM_TONE_COLORS = {
        entity: { main: "#2563eb", soft: "rgba(37, 99, 235, 0.13)", stroke: "rgba(37, 99, 235, 0.32)" },
        negative: { main: "#ef4444", soft: "rgba(239, 68, 68, 0.13)", stroke: "rgba(239, 68, 68, 0.32)" },
        positive: { main: "#10b981", soft: "rgba(16, 185, 129, 0.13)", stroke: "rgba(16, 185, 129, 0.32)" }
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

    /**
     * 输入: 任意文本
     * 输出: 转义 HTML 特殊字符后的纯文本
     * 作用: 防止将后端或第三方字段直接拼接到 innerHTML 时触发 XSS。
     */
    function escapeHtml(text) {
        return String(text === null || text === undefined ? "" : text)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    /**
     * 输入: 普通文本
     * 输出: 转义正则元字符后的字符串
     * 作用: 安全构造关键词高亮正则表达式。
     */
    function escapeRegExp(text) {
        return String(text || "").replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    }

    /**
     * 输入: 原始 URL 字符串与选项 `{ allowRelative }`
     * 输出: 仅放行 http/https（或允许站内静态相对路径）的安全 URL，不合法返回空字符串
     * 作用: 拦截 javascript:/data:/vbscript: 等危险协议链接。
     */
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

    /**
     * 输入: 原始 HTML 字符串
     * 输出: 经过 DOMPurify 清洗后的安全 HTML
     * 作用: 对富文本/摘要 HTML 统一消毒并移除已知失效内网图床与危险脚本。
     */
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

    /**
     * 输入: Markdown 文本
     * 输出: 经 marked 转换并经 DOMPurify 清洗的安全 HTML
     * 作用: 统一替代全站裸调 `marked.parse(...)`，彻底消除 Markdown 注入 XSS 风险。
     */
    function renderSafeMarkdown(markdownText) {
        const raw = String(markdownText || "");
        if (!raw.trim()) return "";
        const parsed = global.marked && typeof global.marked.parse === "function"
            ? global.marked.parse(raw)
            : escapeHtml(raw).replace(/\n/g, "<br>");
        return sanitizeHtml(parsed);
    }

    /**
     * 输入: 安全清洗后的 HTML 文本
     * 输出: 纯文本长度与去标签后的纯文本
     * 作用: 使用 DOMParser 在离线文档中提取文本，避免离屏 div.innerHTML 触发事件或发起图片请求。
     */
    function extractPlainText(safeHtml) {
        if (!safeHtml) return "";
        try {
            const doc = new DOMParser().parseFromString(safeHtml, "text/html");
            return (doc.body && doc.body.textContent) ? doc.body.textContent : "";
        } catch (e) {
            return String(safeHtml).replace(/<[^>]+>/g, "");
        }
    }

    /**
     * 输入: Date 对象（默认当前本地时间）
     * 输出: 本地时区 `YYYY-MM-DD` 字符串
     * 作用: 避免 `toISOString().split('T')[0]` 在东八区 00:00-08:00 返回前一天日期。
     */
    function formatLocalDate(date) {
        const d = date instanceof Date ? date : new Date();
        const pad = function (n) { return String(n).padStart(2, "0"); };
        return d.getFullYear() + "-" + pad(d.getMonth() + 1) + "-" + pad(d.getDate());
    }

    /**
     * 输入: 情感标签文本
     * 输出: 对应的样式类名
     * 作用: 统一正/负/中立情绪徽章配色。
     */
    function sentimentClass(label) {
        const v = String(label || "").trim();
        if (v === "正面") return "sent-pos";
        if (v === "负面") return "sent-neg";
        return "sent-neu";
    }

    /**
     * 输入: 目标函数与防抖毫秒数
     * 输出: 防抖包装函数
     * 作用: 降低 resize 与滚动/输入高频事件开销。
     */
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

    /**
     * 输入: 按钮元素、异步回调与可选加载中文案
     * 输出: 异步执行结果
     * 作用: 防止用户连续点击导致重复提交，并自动恢复按钮状态。
     */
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
        getTermTone: getTermTone,
        buildCooccurrenceSymbol: buildCooccurrenceSymbol,
        styleCooccurrenceNodes: styleCooccurrenceNodes
    };
})(window);
