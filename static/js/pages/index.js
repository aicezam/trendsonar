// 本文件承载首页新闻流、筛选器、URL 状态同步、智能体流式对话以及共享详情/词项弹窗联动。
(function () {
    "use strict";

    const UI = window.TrendSonarUI;

    // 全局错误提示：使用纯文本转义避免错误消息触发 DOM 注入。
    window.onerror = function (msg, url, line, col, error) {
        console.error("Global Error:", msg, error);
        const loading = document.getElementById("loadingState");
        if (loading) {
            loading.classList.remove("hidden");
            const br = document.createElement("br");
            const span = document.createElement("span");
            span.className = "inline-error";
            span.textContent = "系统错误: " + String(msg || "未知异常");
            loading.appendChild(br);
            loading.appendChild(span);
        }
        return false;
    };

    const pageDataEl = document.getElementById("page-data");
    const pageData = pageDataEl ? JSON.parse(pageDataEl.textContent || "{}") : {};
    const indexDefaults = (pageData.uiDefaults && pageData.uiDefaults.INDEX) || {};
    const DEFAULT_INDEX_TIME_RANGE = indexDefaults.TIME_RANGE || "today";
    const DEFAULT_INDEX_SORT_BY = indexDefaults.SORT_BY || "heat";
    const todayValue = UI.formatLocalDate(new Date());

    const TIME_OPTIONS = [
        { label: "今日", value: "today" },
        { label: "24小时", value: "24h" },
        { label: "3天内", value: "3d" },
        { label: "7天内", value: "7d" },
        { label: "本周", value: "week" },
        { label: "本月", value: "month" },
        { label: "今年", value: "year" },
        { label: "所有时间", value: "all" },
        { label: "其他", value: "other" }
    ];

    // 页面状态集中管理，避免筛选、分页、流式对话状态互相污染。
    const state = {
        list: [],
        page: 1,
        pageSize: 20,
        searchPageSize: 20,
        loading: false,
        hasMore: true,
        isGenerating: false,
        newsAbortController: null,
        newsRequestSeq: 0,
        filter: {
            q: "",
            source: "",
            category: "all",
            region: "",
            sortBy: DEFAULT_INDEX_SORT_BY,
            dateOption: DEFAULT_INDEX_TIME_RANGE,
            dateTouched: false,
            startDate: DEFAULT_INDEX_TIME_RANGE === "today" ? todayValue : "",
            endDate: DEFAULT_INDEX_TIME_RANGE === "today" ? todayValue : ""
        },
        chat: {
            isOpen: false,
            isSending: false,
            useBackup: false,
            abortController: null,
            conversationId: localStorage.getItem("agent_conversation_id") || ""
        }
    };

    const els = {
        mobileMenu: document.getElementById("mobileMenu"),
        mobileMoreBtn: document.getElementById("mobileMoreBtn"),
        closeMobileMenu: document.getElementById("closeMobileMenu"),
        applyMobileFilter: document.getElementById("applyMobileFilter"),

        mobileTopSearchInput: document.getElementById("mobileTopSearchInput"),
        mobileTopSearchBtn: document.getElementById("mobileTopSearchBtn"),
        desktopSearch: document.getElementById("desktopSearchInput"),
        desktopSearchBtn: document.getElementById("desktopSearchBtn"),
        desktopResetBtn: document.getElementById("desktopResetBtn"),

        mobileDateRange: document.getElementById("mobileDateRange"),
        mobileStartDate: document.getElementById("mobileStartDate"),
        mobileEndDate: document.getElementById("mobileEndDate"),

        desktopDateRange: document.getElementById("desktopDateRange"),
        desktopStartDate: document.getElementById("desktopStartDate"),
        desktopEndDate: document.getElementById("desktopEndDate"),

        mobileTimeContainer: document.getElementById("mobileTimeOptions"),
        desktopTimeSelect: document.getElementById("desktopTimeSelect"),

        categoryTabs: document.getElementById("categoryTabs"),

        mobileRegionContainer: document.getElementById("mobileRegionContainer"),
        desktopRegionSelect: "desktopRegionSelect",

        mobileSourceContainer: document.getElementById("mobileSourceContainer"),
        desktopSourceSelect: "desktopSourceSelect",

        newsList: document.getElementById("newsList"),
        loading: document.getElementById("loadingState"),

        sortBtns: {
            mobileHeat: document.getElementById("mobileSortHeat"),
            mobileDate: document.getElementById("mobileSortDate"),
            desktopHeat: document.getElementById("desktopSortHeat"),
            desktopDate: document.getElementById("desktopSortDate")
        },

        chatBtn: document.getElementById("chatBtn"),
        chatBackdrop: document.getElementById("chatBackdrop"),
        chatWindow: document.getElementById("chatWindow"),
        chatNewBtn: document.getElementById("chatNewBtn"),
        chatExpandBtn: document.getElementById("chatExpandBtn"),
        closeChat: document.getElementById("closeChat"),
        chatMessages: document.getElementById("chatMessages"),
        chatInput: document.getElementById("chatInput"),
        chatSend: document.getElementById("chatSend"),
        chatStop: document.getElementById("chatStop"),
        modelSwitch: document.getElementById("modelSwitch"),

        activeFiltersBar: document.getElementById("activeFiltersBar"),
        activeFiltersChips: document.getElementById("activeFiltersChips"),
        filterResultMeta: document.getElementById("filterResultMeta")
    };

    let msRegion = null;
    let msSource = null;
    let msMobileRegion = null;
    let msMobileSource = null;

    // 共享弹窗控制器：详情与词项分析互相联动。
    const termModal = window.TrendSonarTermModal.create({
        modalId: "termAnalysisModal",
        closeBtnId: "termAnalysisCloseBtn",
        titleId: "termAnalysisTitle",
        bodyId: "termAnalysisBody",
        otherModalId: "newsDetailModal",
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
            const item = state.list.find(function (i) { return Number(i.id) === Number(id); });
            if (item) item.summary = summary;
            const box = document.getElementById("summary-" + id);
            if (box) box.innerHTML = renderSummaryHtml(summary, id);
        }
    });

    window.openNewsDetail = function (id, options) {
        return newsModal.open(id, options);
    };

    function isMobile() {
        return window.innerWidth <= 768;
    }

    /**
     * 输入: 浏览器当前 URL 查询参数
     * 输出: 无，直接回填 `state.filter`
     * 作用: 支持刷新或分享带筛选条件的首页链接时自动恢复状态。
     */
    function hydrateFilterFromUrl() {
        try {
            const params = new URLSearchParams(window.location.search);
            const q = (params.get("q") || "").trim();
            const category = (params.get("category") || "").trim();
            const region = (params.get("region") || "").trim();
            const source = (params.get("source") || "").trim();
            const sortBy = (params.get("sort_by") || "").trim();
            const dateOpt = (params.get("date") || "").trim();
            const startDate = (params.get("start_date") || "").trim();
            const endDate = (params.get("end_date") || "").trim();

            if (q) state.filter.q = q;
            if (category) state.filter.category = category;
            if (region) state.filter.region = region;
            if (source) state.filter.source = source;
            if (sortBy === "heat" || sortBy === "date") state.filter.sortBy = sortBy;
            if (TIME_OPTIONS.some(function (o) { return o.value === dateOpt; })) {
                state.filter.dateOption = dateOpt;
                state.filter.dateTouched = true;
                if (dateOpt === "other") {
                    state.filter.startDate = startDate;
                    state.filter.endDate = endDate;
                } else if (dateOpt === "today") {
                    const today = UI.formatLocalDate(new Date());
                    state.filter.startDate = today;
                    state.filter.endDate = today;
                } else {
                    state.filter.startDate = "";
                    state.filter.endDate = "";
                }
            }
            if (els.desktopSearch) els.desktopSearch.value = state.filter.q;
            if (els.mobileTopSearchInput) els.mobileTopSearchInput.value = state.filter.q;
        } catch (e) {}
    }

    /**
     * 输入: 无（读取当前 `state.filter`）
     * 输出: 无，静默更新浏览器地址栏查询参数
     * 作用: 保持地址栏与筛选状态一致，便于刷新恢复和链接分享。
     */
    function syncUrlParams() {
        try {
            const params = new URLSearchParams();
            if (state.filter.q) params.set("q", state.filter.q);
            if (state.filter.category && state.filter.category !== "all") params.set("category", state.filter.category);
            if (state.filter.region) params.set("region", state.filter.region);
            if (state.filter.source) params.set("source", state.filter.source);
            if (state.filter.sortBy !== DEFAULT_INDEX_SORT_BY) params.set("sort_by", state.filter.sortBy);
            if (state.filter.dateOption !== DEFAULT_INDEX_TIME_RANGE) params.set("date", state.filter.dateOption);
            if (state.filter.dateOption === "other") {
                if (state.filter.startDate) params.set("start_date", state.filter.startDate);
                if (state.filter.endDate) params.set("end_date", state.filter.endDate);
            }
            const qs = params.toString();
            const nextUrl = window.location.pathname + (qs ? "?" + qs : "");
            window.history.replaceState(null, "", nextUrl);
        } catch (e) {}
    }

    async function init() {
        hydrateFilterFromUrl();
        renderTimeOptions();
        await Promise.all([fetchRegions(), fetchCategories(), fetchSources()]);

        state.chat.isOpen = false;
        els.chatWindow.classList.toggle("show", false);
        els.chatBtn.setAttribute("aria-expanded", "false");

        updateUIState();
        bindEvents();
        bindChatEvents();
        fetchNews(true);

        document.addEventListener("click", function (e) {
            if (!e.target.closest(".ms-container")) {
                document.querySelectorAll(".ms-dropdown.show").forEach(function (d) {
                    d.classList.remove("show");
                });
            }
        });
    }

    function bindEvents() {
        els.mobileMoreBtn.onclick = function () { els.mobileMenu.classList.add("show"); };
        els.closeMobileMenu.onclick = function () { els.mobileMenu.classList.remove("show"); };
        els.mobileMenu.onclick = function (e) {
            if (e.target === els.mobileMenu) els.mobileMenu.classList.remove("show");
        };

        const applyKeywordSearch = function (value) {
            state.filter.q = String(value || "").trim();
            if (state.filter.q && !state.filter.dateTouched) {
                setTimeOption("all", { auto: true, skipFetch: true });
            }
            els.mobileTopSearchInput.value = state.filter.q;
            els.desktopSearch.value = state.filter.q;
        };

        const onSearchKey = function (e) {
            if (e.key === "Enter") {
                applyKeywordSearch(e.target.value);
                fetchNews(true);
            }
        };
        els.mobileTopSearchInput.onkeyup = onSearchKey;
        els.desktopSearch.onkeyup = onSearchKey;

        els.mobileTopSearchBtn.onclick = function () {
            applyKeywordSearch(els.mobileTopSearchInput.value);
            fetchNews(true);
        };
        els.desktopSearchBtn.onclick = function () {
            applyKeywordSearch(els.desktopSearch.value);
            fetchNews(true);
        };

        els.desktopResetBtn.onclick = function () {
            state.filter.q = "";
            state.filter.category = "all";
            state.filter.dateOption = DEFAULT_INDEX_TIME_RANGE;
            state.filter.sortBy = DEFAULT_INDEX_SORT_BY;
            state.filter.startDate = "";
            state.filter.endDate = "";
            state.filter.source = "";
            state.filter.region = "";
            state.filter.dateTouched = false;

            els.desktopSearch.value = "";
            els.mobileTopSearchInput.value = "";
            if (msSource) msSource.updateSelected("");
            if (msMobileSource) msMobileSource.updateSelected("");
            if (msRegion) msRegion.updateSelected("");
            if (msMobileRegion) msMobileRegion.updateSelected("");

            if (els.categoryTabs) {
                Array.from(els.categoryTabs.children).forEach(function (tab, idx) {
                    tab.classList.toggle("active", idx === 0);
                });
            }

            setTimeOption(DEFAULT_INDEX_TIME_RANGE, { auto: true, skipFetch: true });
            fetchNews(true);
        };

        const onDateChange = function (e, type) {
            state.filter.dateTouched = true;
            const val = e.target.value;
            if (type === "start") state.filter.startDate = val;
            else state.filter.endDate = val;

            els.mobileStartDate.value = state.filter.startDate;
            els.desktopStartDate.value = state.filter.startDate;
            els.mobileEndDate.value = state.filter.endDate;
            els.desktopEndDate.value = state.filter.endDate;

            if (!isMobile() && state.filter.startDate && state.filter.endDate) {
                fetchNews(true);
            }
        };

        els.mobileStartDate.onchange = function (e) { onDateChange(e, "start"); };
        els.desktopStartDate.onchange = function (e) { onDateChange(e, "start"); };
        els.mobileEndDate.onchange = function (e) { onDateChange(e, "end"); };
        els.desktopEndDate.onchange = function (e) { onDateChange(e, "end"); };

        els.desktopTimeSelect.onchange = function (e) {
            setTimeOption(e.target.value);
        };

        const setSort = function (val) {
            state.filter.sortBy = val;
            updateUIState();
            if (!isMobile()) fetchNews(true);
        };
        els.sortBtns.mobileHeat.onclick = function () { setSort("heat"); };
        els.sortBtns.mobileDate.onclick = function () { setSort("date"); };
        els.sortBtns.desktopHeat.onclick = function () { setSort("heat"); };
        els.sortBtns.desktopDate.onclick = function () { setSort("date"); };

        els.applyMobileFilter.onclick = function () {
            applyKeywordSearch(els.mobileTopSearchInput.value);
            els.mobileMenu.classList.remove("show");
            fetchNews(true);
        };

        window.addEventListener("scroll", UI.debounce(function () {
            if ((window.innerHeight + window.scrollY) >= document.body.offsetHeight - 240) {
                fetchNews(false);
            }
        }, 120), { passive: true });

        // 逐层响应 ESC：按实际 z-index 层级优先关闭视觉最顶层弹窗/抽屉/聊天窗。
        document.addEventListener("keydown", function (e) {
            if (e.key !== "Escape") return;
            const newsEl = document.getElementById("newsDetailModal");
            const newsStacked = Boolean(newsEl && newsEl.classList.contains("stacked"));
            if (newsModal.isOpen() && newsStacked) {
                newsModal.close();
            } else if (termModal.isOpen()) {
                termModal.close();
            } else if (newsModal.isOpen()) {
                newsModal.close();
            } else if (els.mobileMenu && els.mobileMenu.classList.contains("show")) {
                els.mobileMenu.classList.remove("show");
            } else if (state.chat.isOpen) {
                setChatOpen(false);
            }
        });

        window.addEventListener("pagehide", function () {
            if (state.newsAbortController) state.newsAbortController.abort();
            if (state.chat.abortController) state.chat.abortController.abort();
        });
    }

    async function fetchRegions() {
        try {
            const res = await fetch("/api/regions");
            if (!res.ok) throw new Error(res.status);
            const list = await res.json();
            const options = list.map(function (r) { return { label: r, value: r }; });

            msRegion = new window.MultiSelect(els.desktopRegionSelect, "全部地区", options, state.filter.region, function (val) {
                state.filter.region = val;
                if (msMobileRegion) msMobileRegion.updateSelected(val);
                fetchNews(true);
            });

            msMobileRegion = new window.MultiSelect(els.mobileRegionContainer, "全部地区", options, state.filter.region, function (val) {
                state.filter.region = val;
                if (msRegion) msRegion.updateSelected(val);
            });
        } catch (e) {
            console.error("Fetch Regions Error:", e);
            msRegion = new window.MultiSelect(els.desktopRegionSelect, "加载失败", [], "", function () {});
        }
    }

    async function fetchCategories() {
        try {
            const res = await fetch("/api/categories");
            if (!res.ok) throw new Error(res.status);
            const list = await res.json();
            const otherIndex = list.indexOf("其他");
            if (otherIndex > -1) list.push(list.splice(otherIndex, 1)[0]);
            renderCategoryTabs(["全部"].concat(list));
        } catch (e) {
            console.error("Fetch Categories Error:", e);
            renderCategoryTabs(["全部"]);
        }
    }

    function renderCategoryTabs(categories) {
        if (!els.categoryTabs) return;
        els.categoryTabs.innerHTML = "";
        categories.forEach(function (cat) {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "category-tab-item";
            btn.setAttribute("role", "tab");
            btn.textContent = cat;
            const isAll = state.filter.category === "all" || !state.filter.category;
            const isActive = (cat === "全部" && isAll) || (cat === state.filter.category);
            btn.classList.toggle("active", isActive);
            btn.setAttribute("aria-selected", String(isActive));

            btn.onclick = function () {
                state.filter.category = (cat === "全部") ? "all" : cat;
                Array.from(els.categoryTabs.children).forEach(function (c) {
                    c.classList.remove("active");
                    c.setAttribute("aria-selected", "false");
                });
                btn.classList.add("active");
                btn.setAttribute("aria-selected", "true");
                const container = els.categoryTabs;
                const scrollLeft = btn.offsetLeft - (container.offsetWidth / 2) + (btn.offsetWidth / 2);
                container.scrollTo({ left: scrollLeft, behavior: "smooth" });
                fetchNews(true);
            };
            els.categoryTabs.appendChild(btn);
        });
    }

    async function fetchSources() {
        try {
            const res = await fetch("/api/sources");
            if (!res.ok) throw new Error(res.status);
            const list = await res.json();
            const options = list.map(function (s) { return { label: s, value: s }; });

            msSource = new window.MultiSelect(els.desktopSourceSelect, "全部来源", options, state.filter.source, function (val) {
                state.filter.source = val;
                if (msMobileSource) msMobileSource.updateSelected(val);
                fetchNews(true);
            });

            msMobileSource = new window.MultiSelect(els.mobileSourceContainer, "全部来源", options, state.filter.source, function (val) {
                state.filter.source = val;
                if (msSource) msSource.updateSelected(val);
            });
        } catch (e) {
            console.error("Fetch Sources Error:", e);
            msSource = new window.MultiSelect(els.desktopSourceSelect, "加载失败", [], "", function () {});
        }
    }

    function renderTimeOptions() {
        els.mobileTimeContainer.innerHTML = "";
        TIME_OPTIONS.forEach(function (opt) {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "btn-filter";
            btn.textContent = opt.label;
            btn.dataset.val = opt.value;
            btn.onclick = function () { setTimeOption(opt.value); };
            els.mobileTimeContainer.appendChild(btn);
        });

        els.desktopTimeSelect.innerHTML = "";
        TIME_OPTIONS.forEach(function (opt) {
            const o = document.createElement("option");
            o.value = opt.value;
            o.textContent = opt.label;
            els.desktopTimeSelect.appendChild(o);
        });
    }

    function setChatOpen(open) {
        state.chat.isOpen = Boolean(open);
        els.chatWindow.classList.toggle("show", state.chat.isOpen);
        if (els.chatBackdrop) els.chatBackdrop.classList.toggle("show", state.chat.isOpen);
        els.chatBtn.setAttribute("aria-expanded", String(state.chat.isOpen));
        if (state.chat.isOpen) els.chatInput.focus();
    }

    function resetChatConversation() {
        if (state.chat.abortController) state.chat.abortController.abort();
        state.chat.conversationId = "";
        try { localStorage.removeItem("agent_conversation_id"); } catch (e) {}
        els.chatMessages.innerHTML = '<div class="message ai">已开启新对话，请问有什么可以帮你？</div>';
        UI.showToast("已开启新对话", "info", 2000);
        els.chatInput.focus();
    }

    function renderActiveFilters() {
        if (!els.activeFiltersBar || !els.activeFiltersChips) return;
        const chips = [];
        if (state.filter.q) chips.push({ key: "q", label: "关键词：" + state.filter.q });
        if (state.filter.category && state.filter.category !== "all") chips.push({ key: "category", label: "分类：" + state.filter.category });
        if (state.filter.dateOption !== DEFAULT_INDEX_TIME_RANGE) {
            const opt = TIME_OPTIONS.find(function (o) { return o.value === state.filter.dateOption; });
            const rangeText = state.filter.dateOption === "other"
                ? ((state.filter.startDate || "不限") + " ~ " + (state.filter.endDate || "不限"))
                : (opt ? opt.label : state.filter.dateOption);
            chips.push({ key: "date", label: "时间：" + rangeText });
        }
        if (state.filter.source) chips.push({ key: "source", label: "来源：" + state.filter.source });
        if (state.filter.region) chips.push({ key: "region", label: "地区：" + state.filter.region });

        els.activeFiltersChips.innerHTML = chips.map(function (c) {
            return '<span class="filter-chip">' + UI.escapeHtml(c.label) +
                '<button type="button" data-clear-filter="' + c.key + '" aria-label="移除筛选 ' + UI.escapeHtml(c.label) + '">×</button></span>';
        }).join("");

        const countText = state.list.length ? ("已加载 " + state.list.length + " 条" + (state.hasMore ? "+" : "")) : "";
        if (els.filterResultMeta) els.filterResultMeta.textContent = countText;
        els.activeFiltersBar.classList.toggle("is-hidden", chips.length === 0 && !countText);
    }

    function clearSingleFilter(key) {
        if (key === "q") {
            state.filter.q = "";
            els.desktopSearch.value = "";
            els.mobileTopSearchInput.value = "";
        } else if (key === "category") {
            state.filter.category = "all";
            Array.from(els.categoryTabs.children).forEach(function (tab, idx) {
                tab.classList.toggle("active", idx === 0);
                tab.setAttribute("aria-selected", String(idx === 0));
            });
        } else if (key === "date") {
            state.filter.dateTouched = false;
            setTimeOption(DEFAULT_INDEX_TIME_RANGE, { auto: true, skipFetch: true });
        } else if (key === "source") {
            state.filter.source = "";
            if (msSource) msSource.updateSelected("");
            if (msMobileSource) msMobileSource.updateSelected("");
        } else if (key === "region") {
            state.filter.region = "";
            if (msRegion) msRegion.updateSelected("");
            if (msMobileRegion) msMobileRegion.updateSelected("");
        }
        fetchNews(true);
    }

    function setChatBusyUI(busy) {
        state.chat.isSending = busy;
        els.chatSend.disabled = busy;
        els.chatSend.textContent = busy ? "..." : "发送";
        if (els.chatStop) {
            els.chatStop.classList.toggle("is-hidden", !busy);
        }
    }

    function bindChatEvents() {
        els.chatBtn.onclick = function () { setChatOpen(!state.chat.isOpen); };
        els.closeChat.onclick = function () { setChatOpen(false); };
        if (els.chatBackdrop) els.chatBackdrop.onclick = function () { setChatOpen(false); };
        if (els.chatNewBtn) els.chatNewBtn.onclick = resetChatConversation;
        if (els.chatExpandBtn) {
            els.chatExpandBtn.onclick = function () {
                const expanded = els.chatWindow.classList.toggle("expanded");
                els.chatExpandBtn.textContent = expanded ? "标准" : "加宽";
            };
        }
        if (els.activeFiltersChips) {
            els.activeFiltersChips.addEventListener("click", function (e) {
                const btn = e.target.closest("[data-clear-filter]");
                if (btn) clearSingleFilter(btn.dataset.clearFilter);
            });
        }

        els.modelSwitch.onclick = function () {
            state.chat.useBackup = !state.chat.useBackup;
            els.modelSwitch.classList.toggle("active", state.chat.useBackup);
            els.modelSwitch.textContent = state.chat.useBackup ? "Backup" : "Main";
        };

        if (els.chatStop) {
            els.chatStop.onclick = function () {
                if (state.chat.abortController) {
                    state.chat.abortController.abort();
                }
            };
        }

        const sendQuickMsg = function (text) {
            if (state.chat.isSending) return;
            els.chatInput.value = text;
            sendMsg();
        };

        document.querySelectorAll("[data-quick-msg]").forEach(function (chip) {
            chip.addEventListener("click", function () { sendQuickMsg(chip.dataset.quickMsg || ""); });
        });

        const sendMsg = async function () {
            const text = els.chatInput.value.trim();
            if (!text || state.chat.isSending) return;

            appendMessage(text, "user");
            els.chatInput.value = "";
            setChatBusyUI(true);

            const aiMsgId = appendMessage("", "ai");
            const aiMsgEl = document.getElementById(aiMsgId);
            aiMsgEl.classList.add("agent-message");

            const renderState = {
                answer: "",
                status: "智能体思考中...",
                done: false,
                tools: [],
                toolMap: new Map(),
                references: new Map(),
                terms: new Map()
            };
            let rafId = null;
            let pendingScroll = true;
            const flushRender = function (forceScroll) {
                if (rafId !== null) {
                    cancelAnimationFrame(rafId);
                    rafId = null;
                }
                renderAgentMessage(aiMsgEl, renderState, forceScroll);
            };
            const scheduleRender = function (shouldFollow) {
                pendingScroll = shouldFollow;
                if (rafId !== null) return;
                rafId = requestAnimationFrame(function () {
                    rafId = null;
                    renderAgentMessage(aiMsgEl, renderState, pendingScroll);
                });
            };

            flushRender(true);

            const controller = new AbortController();
            state.chat.abortController = controller;

            try {
                const payload = {
                    query: text,
                    use_backup: state.chat.useBackup
                };
                if (state.chat.conversationId) {
                    payload.conversation_id = state.chat.conversationId;
                }

                const response = await fetch("/api/agent/chat", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(payload),
                    signal: controller.signal
                });
                if (!response.ok) {
                    const errBody = await response.json().catch(function () { return {}; });
                    throw new Error(errBody.detail || ("HTTP " + response.status));
                }

                const reader = response.body.getReader();
                const decoder = new TextDecoder();
                let buffer = "";

                while (true) {
                    const chunk = await reader.read();
                    if (chunk.done) break;
                    buffer += decoder.decode(chunk.value, { stream: true });
                    const lines = buffer.split("\n");
                    buffer = lines.pop() || "";
                    for (let i = 0; i < lines.length; i++) {
                        const line = lines[i];
                        if (!line.trim()) continue;
                        const shouldFollow = shouldAutoScrollChat();
                        handleAgentEvent(line, renderState);
                        scheduleRender(shouldFollow);
                    }
                }
                if (buffer.trim()) {
                    handleAgentEvent(buffer, renderState);
                }
                if (!renderState.done) {
                    renderState.status = "";
                    renderState.done = true;
                }
                flushRender(shouldAutoScrollChat());
            } catch (e) {
                if (e && e.name === "AbortError") {
                    renderState.status = "已停止生成";
                    renderState.done = true;
                    flushRender(shouldAutoScrollChat());
                } else {
                    renderState.status = "调用失败";
                    renderState.done = true;
                    renderState.answer += "\n\n[出错: " + String((e && e.message) || "请求失败") + "]";
                    flushRender(shouldAutoScrollChat());
                }
            } finally {
                if (rafId !== null) cancelAnimationFrame(rafId);
                if (state.chat.abortController === controller) {
                    state.chat.abortController = null;
                }
                setChatBusyUI(false);
            }
        };

        els.chatSend.onclick = sendMsg;
        els.chatInput.onkeyup = function (e) {
            if (e.key === "Enter") sendMsg();
        };
    }

    function handleAgentEvent(line, renderState) {
        let event;
        try {
            event = JSON.parse(line);
        } catch (e) {
            renderState.answer += line;
            return;
        }

        if (event.type === "conversation" && event.conversation_id) {
            state.chat.conversationId = event.conversation_id;
            try { localStorage.setItem("agent_conversation_id", event.conversation_id); } catch (e) {}
            return;
        }

        if (event.type === "tool_call") {
            const item = {
                id: event.tool_call_id || ("tool-" + Date.now() + "-" + renderState.tools.length),
                name: event.tool_name || "unknown_tool",
                args: event.args || {},
                result: null,
                status: "running"
            };
            renderState.tools.push(item);
            renderState.toolMap.set(item.id, item);
            renderState.status = "正在调用工具：" + item.name;
            return;
        }

        if (event.type === "tool_result") {
            const item = renderState.toolMap.get(event.tool_call_id);
            if (item) {
                item.result = event.content;
                item.status = event.outcome === "success" ? "done" : "failed";
            } else {
                renderState.tools.push({
                    id: event.tool_call_id || ("tool-result-" + Date.now()),
                    name: event.tool_name || "unknown_tool",
                    args: {},
                    result: event.content,
                    status: event.outcome === "success" ? "done" : "failed"
                });
            }
            mergeAgentMeta(renderState, event);
            renderState.status = "工具调用完成，正在整理答案...";
            return;
        }

        if (event.type === "agent_meta") {
            mergeAgentMeta(renderState, event);
            return;
        }

        if (event.type === "answer_delta") {
            renderState.answer += event.content || "";
            renderState.status = renderState.answer ? "" : "正在生成回复...";
            return;
        }

        if (event.type === "answer_done") {
            if (event.content) renderState.answer = event.content;
            renderState.status = "";
            renderState.done = true;
            return;
        }

        if (event.type === "error") {
            renderState.status = "智能体出错";
            renderState.done = true;
            renderState.answer += "\n\n[出错: " + String(event.message || "未知错误") + "]";
        }
    }

    function shouldAutoScrollChat() {
        const el = els.chatMessages;
        return el.scrollHeight - el.scrollTop - el.clientHeight < 72;
    }

    function scrollChatToBottom() {
        els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
    }

    function renderAgentMessage(container, renderState, shouldScroll) {
        const toolsHtml = renderState.tools.length
            ? '<div class="agent-tool-list">' + renderState.tools.map(renderToolTrace).join("") + "</div>"
            : "";
        const statusHtml = renderState.status
            ? '<div class="agent-status"><span class="inline-loading">' + UI.escapeHtml(renderState.status) + "</span></div>"
            : "";
        const answerHtml = renderState.answer
            ? '<div class="agent-answer markdown-body">' + renderAgentAnswer(renderState.answer, renderState) + "</div>"
            : "";
        const referencesHtml = renderState.done ? renderAgentReferences(renderState) : "";
        container.innerHTML = statusHtml + toolsHtml + answerHtml + referencesHtml;
        bindAgentMessageActions(container);
        if (shouldScroll !== false) scrollChatToBottom();
    }

    function mergeAgentMeta(renderState, event) {
        const meta = event && typeof event.meta === "object" && event.meta ? event.meta : {};
        const refs = [].concat(
            Array.isArray(event.references) ? event.references : [],
            Array.isArray(meta.references) ? meta.references : []
        );
        refs.forEach(function (ref) {
            const id = Number(ref && ref.id);
            if (!id) return;
            renderState.references.set(String(id), {
                id: id,
                title: String(ref.title || ""),
                source: String(ref.source || ""),
                time: ref.time || "",
                url: String(ref.url || ""),
                summary: String(ref.summary || "")
            });
        });

        const terms = [].concat(
            Array.isArray(event.terms) ? event.terms : [],
            Array.isArray(meta.terms) ? meta.terms : []
        );
        terms.forEach(function (item) {
            const term = String((item && item.term) || "").trim();
            if (term.length < 2) return;
            renderState.terms.set(term.toLowerCase(), {
                term: term,
                type: String(item.type || "keyword")
            });
        });
    }

    function renderAgentAnswer(answer, renderState) {
        const extracted = extractSuggestionsFromAnswer(answer);
        const safeHtml = UI.renderSafeMarkdown(extracted.body);
        const withCitations = enhanceAgentCitations(safeHtml, renderState);
        const withTerms = enhanceAgentTerms(withCitations, renderState);
        return withTerms + (renderState.done ? renderAgentSuggestions(extracted.suggestions) : "");
    }

    function extractSuggestionsFromAnswer(answer) {
        const text = String(answer || "");
        const suggestions = [];
        const body = text.replace(/<<建议:([^<>]+)>>/g, function (_, suggestion) {
            const clean = String(suggestion || "").trim();
            if (clean) suggestions.push(clean);
            return "";
        }).trim();
        return { body: body, suggestions: suggestions };
    }

    function renderAgentSuggestions(suggestions) {
        if (!suggestions || !suggestions.length) return "";
        return '<div class="agent-suggestions">' +
            suggestions.map(function (s) {
                return '<button type="button" class="agent-suggestion" data-suggestion="' + UI.escapeHtml(s) + '">' + UI.escapeHtml(s) + "</button>";
            }).join("") +
        "</div>";
    }

    function enhanceAgentCitations(html, renderState) {
        if (!html) return "";
        const doc = new DOMParser().parseFromString(html, "text/html");
        const box = doc.body;
        const pattern = /\[新闻:(\d+)\]/g;
        const walker = doc.createTreeWalker(box, NodeFilter.SHOW_TEXT, {
            acceptNode: function (node) {
                const parent = node.parentElement;
                if (!parent || parent.closest("a,button,script,style")) return NodeFilter.FILTER_REJECT;
                pattern.lastIndex = 0;
                return pattern.test(node.nodeValue || "") ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT;
            }
        });
        const textNodes = [];
        while (walker.nextNode()) textNodes.push(walker.currentNode);
        textNodes.forEach(function (node) {
            pattern.lastIndex = 0;
            const text = node.nodeValue || "";
            const frag = doc.createDocumentFragment();
            let last = 0;
            text.replace(pattern, function (match, id, offset) {
                if (offset > last) frag.appendChild(doc.createTextNode(text.slice(last, offset)));
                const btn = doc.createElement("button");
                btn.type = "button";
                btn.className = "agent-citation";
                btn.dataset.newsId = id;
                btn.textContent = "[" + id + "]";
                const ref = renderState.references.get(String(id));
                btn.title = (ref && ref.title) || "查看引用新闻";
                frag.appendChild(btn);
                last = offset + match.length;
                return match;
            });
            if (last < text.length) frag.appendChild(doc.createTextNode(text.slice(last)));
            node.parentNode.replaceChild(frag, node);
        });
        return box.innerHTML;
    }

    function enhanceAgentTerms(html, renderState) {
        const terms = Array.from(renderState.terms.values())
            .map(function (item) { return item.term; })
            .filter(function (term) { return term && term.length >= 2; })
            .sort(function (a, b) { return b.length - a.length; })
            .slice(0, 80);
        if (!html || !terms.length) return html || "";
        const doc = new DOMParser().parseFromString(html, "text/html");
        const box = doc.body;
        const pattern = new RegExp("(" + terms.map(UI.escapeRegExp).join("|") + ")", "g");
        const walker = doc.createTreeWalker(box, NodeFilter.SHOW_TEXT, {
            acceptNode: function (node) {
                const parent = node.parentElement;
                if (!parent || parent.closest("a,button,code,pre,.agent-clickable-term,script,style")) {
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
                span.className = "agent-clickable-term";
                span.textContent = match;
                span.dataset.term = match;
                span.title = "点击查看词项分析";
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

    function renderAgentReferences(renderState) {
        const refs = Array.from(renderState.references.values()).slice(0, 12);
        if (!refs.length) return "";
        return '<details class="agent-reference-panel">' +
            '<summary class="agent-reference-title">' +
                '<span class="agent-reference-label"><span>引用新闻</span><span class="agent-reference-count">' + refs.length + "</span></span>" +
                '<span class="agent-reference-toggle" aria-hidden="true"></span>' +
            "</summary>" +
            '<div class="agent-reference-list">' +
                refs.map(function (ref) {
                    return '<button type="button" class="agent-reference-item" data-news-id="' + Number(ref.id) + '">' +
                        '<span class="agent-reference-index">[' + Number(ref.id) + "]</span>" +
                        "<span>" + UI.escapeHtml(ref.title || "未命名新闻") + "</span>" +
                    "</button>";
                }).join("") +
            "</div>" +
        "</details>";
    }

    function bindAgentMessageActions(container) {
        container.querySelectorAll("[data-news-id]").forEach(function (el) {
            el.onclick = function () { newsModal.open(Number(el.dataset.newsId || 0)); };
        });
        container.querySelectorAll("[data-term]").forEach(function (el) {
            el.onclick = function () { termModal.open(el.dataset.term || el.textContent); };
            el.onkeydown = function (event) {
                if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    termModal.open(el.dataset.term || el.textContent);
                }
            };
        });
        container.querySelectorAll("[data-suggestion]").forEach(function (el) {
            el.onclick = function () {
                els.chatInput.value = el.dataset.suggestion || "";
                els.chatInput.focus();
            };
        });
    }

    function renderToolTrace(item) {
        const statusText = item.status === "done" ? "完成" : (item.status === "failed" ? "失败" : "运行中");
        const statusClass = item.status === "done" ? "agent-tool-done" : (item.status === "failed" ? "agent-tool-failed" : "agent-tool-running");
        const body = { input: item.args || {}, output: compactToolOutput(item.result) };
        return '<details class="agent-tool" ' + (item.status === "running" ? "open" : "") + ">" +
            "<summary>" +
                '<span class="agent-tool-name">' + UI.escapeHtml(item.name) + "</span>" +
                '<span class="agent-tool-status ' + statusClass + '">' + statusText + "</span>" +
            "</summary>" +
            "<pre>" + UI.escapeHtml(JSON.stringify(body, null, 2)) + "</pre>" +
        "</details>";
    }

    function compactToolOutput(value) {
        if (value === null || value === undefined) return null;
        if (value && value.truncated && value.preview) {
            return {
                message: value.message || "工具结果较长，前端仅展示预览。",
                truncated: true,
                original_length: value.original_length,
                preview: value.preview
            };
        }
        try {
            const text = JSON.stringify(value, null, 2);
            if (text.length > 5000) {
                return {
                    message: "工具结果较长，前端仅展示前 5000 字预览。",
                    truncated: true,
                    original_length: text.length,
                    preview: text.slice(0, 5000)
                };
            }
            return value;
        } catch (e) {
            const text = String(value || "");
            return text.length > 5000
                ? { message: "工具结果较长，前端仅展示预览。", truncated: true, original_length: text.length, preview: text.slice(0, 5000) }
                : text;
        }
    }

    function appendMessage(text, role) {
        const id = "msg-" + Date.now() + Math.random().toString(36).slice(2, 11);
        const div = document.createElement("div");
        div.className = "message " + role;
        div.id = id;
        div.textContent = text;
        els.chatMessages.appendChild(div);
        scrollChatToBottom();
        return id;
    }

    function getEffectiveDate() {
        if (state.filter.dateOption === "other") return "";
        if (state.filter.dateOption === "today") return UI.formatLocalDate(new Date());
        return state.filter.dateOption;
    }

    function setTimeOption(val, options) {
        const opts = options || {};
        if (!opts.auto) state.filter.dateTouched = true;
        state.filter.dateOption = val;

        const showRange = val === "other";
        els.mobileDateRange.classList.toggle("is-hidden", !showRange);
        els.desktopDateRange.classList.toggle("is-hidden", !showRange);

        if (val === "today") {
            const t = UI.formatLocalDate(new Date());
            state.filter.startDate = t;
            state.filter.endDate = t;
        } else if (val !== "other") {
            state.filter.startDate = "";
            state.filter.endDate = "";
        }

        els.mobileStartDate.value = state.filter.startDate;
        els.desktopStartDate.value = state.filter.startDate;
        els.mobileEndDate.value = state.filter.endDate;
        els.desktopEndDate.value = state.filter.endDate;

        updateUIState();
        if (!opts.skipFetch && !isMobile() && val !== "other") fetchNews(true);
    }

    function updateUIState() {
        Array.from(els.mobileTimeContainer.children).forEach(function (btn) {
            if (btn.tagName === "BUTTON") {
                btn.classList.toggle("active", btn.dataset.val === state.filter.dateOption);
            }
        });
        if (TIME_OPTIONS.some(function (o) { return o.value === state.filter.dateOption; })) {
            els.desktopTimeSelect.value = state.filter.dateOption;
        }
        const s = state.filter.sortBy;
        els.sortBtns.mobileHeat.classList.toggle("active", s === "heat");
        els.sortBtns.mobileDate.classList.toggle("active", s === "date");
        els.sortBtns.desktopHeat.classList.toggle("active", s === "heat");
        els.sortBtns.desktopDate.classList.toggle("active", s === "date");

        els.mobileStartDate.value = state.filter.startDate;
        els.desktopStartDate.value = state.filter.startDate;
        els.mobileEndDate.value = state.filter.endDate;
        els.desktopEndDate.value = state.filter.endDate;
    }

    function formatNewsCardTime(timeValue) {
        if (!timeValue) return "-";
        const date = new Date(timeValue);
        if (Number.isNaN(date.getTime())) return "-";
        const month = date.getMonth() + 1;
        const day = date.getDate();
        const hour = String(date.getHours()).padStart(2, "0");
        const minute = String(date.getMinutes()).padStart(2, "0");
        return month + "/" + day + " " + hour + ":" + minute;
    }

    function buildNewsCard(item, index) {
        const card = document.createElement("div");
        card.className = "news-card";
        card.style.setProperty("--card-index", String(index));

        const newsId = Number(item.id || 0);
        const timeStr = formatNewsCardTime(item.time);
        const hasRelated = Array.isArray(item.sources) && item.sources.length > 1;
        const heatValue = Number(item.heat || 0);
        const sourceCount = Array.isArray(item.sources) ? item.sources.length : 0;
        const sentimentLabel = String(item.sentiment_label || "未分析").trim();
        const sClass = UI.sentimentClass(sentimentLabel);
        const regionText = item.region && item.region !== "其他" ? item.region : "";

        card.innerHTML =
            '<div class="card-body"><div class="content">' +
                '<div class="news-head">' +
                    '<button class="news-title news-title-btn" type="button" data-action="open-news-detail" data-news-id="' + newsId + '">' + UI.escapeHtml(item.title || "(无标题)") + "</button>" +
                "</div>" +
                '<div class="meta-row news-meta-row">' +
                    '<div class="meta-left">' +
                        '<span class="news-meta-item meta-category">' + UI.escapeHtml(item.category || "其他") + "</span>" +
                        '<span class="news-meta-item meta-heat">热度 ' + heatValue.toFixed(1) + "</span>" +
                        '<span class="news-meta-item meta-sentiment ' + sClass + '">' +
                            UI.escapeHtml(sentimentLabel) +
                            (item.sentiment_score !== undefined && item.sentiment_score !== null ? "：" + UI.escapeHtml(item.sentiment_score) : "") +
                        "</span>" +
                        (hasRelated ? '<span class="news-meta-item meta-source">来源 ' + sourceCount + " 个</span>" : "") +
                        (regionText ? '<span class="news-meta-item meta-region">' + UI.escapeHtml(regionText) + "</span>" : "") +
                    "</div>" +
                    '<div class="meta-right">' +
                        '<span class="news-meta-item meta-time">' + UI.escapeHtml(timeStr) + "</span>" +
                        '<button class="news-meta-item meta-action" type="button" data-action="open-news-detail" data-news-id="' + newsId + '">详情</button>' +
                    "</div>" +
                "</div>" +
                '<div class="summary-box" id="summary-' + newsId + '">' +
                    renderSummaryHtml(item.summary, newsId) +
                "</div>" +
            "</div></div>";
        return card;
    }

    function appendNewsCards(items, startIndex) {
        const frag = document.createDocumentFragment();
        items.forEach(function (item, idx) {
            frag.appendChild(buildNewsCard(item, startIndex + idx));
        });
        els.newsList.appendChild(frag);
    }

    async function fetchNews(reset) {
        const isReset = Boolean(reset);
        if (!isReset && (state.loading || !state.hasMore)) return;

        if (isReset) {
            if (state.newsAbortController) {
                state.newsAbortController.abort();
                state.newsAbortController = null;
            }
            state.page = 1;
            state.list = [];
            state.hasMore = true;
            els.newsList.innerHTML = "";
            syncUrlParams();
        }

        const seq = ++state.newsRequestSeq;
        state.loading = true;
        els.loading.textContent = "加载中...";
        els.loading.classList.remove("hidden");

        const controller = new AbortController();
        state.newsAbortController = controller;
        const timeoutId = setTimeout(function () { controller.abort(); }, 15000);

        try {
            const effectivePageSize = state.filter.q ? state.searchPageSize : state.pageSize;
            const effectiveDate = state.filter.q && !state.filter.dateTouched ? "all" : getEffectiveDate();
            const params = new URLSearchParams({
                q: state.filter.q,
                category: state.filter.category === "all" ? "" : state.filter.category,
                region: state.filter.region,
                source: state.filter.source === "all" ? "" : state.filter.source,
                sort_by: state.filter.sortBy,
                page: String(state.page),
                page_size: String(effectivePageSize),
                date: effectiveDate
            });

            if (state.filter.dateOption === "other") {
                if (state.filter.startDate) params.append("start_date", state.filter.startDate);
                if (state.filter.endDate) params.append("end_date", state.filter.endDate);
            }

            const res = await fetch("/api/news?" + params.toString(), { signal: controller.signal });
            clearTimeout(timeoutId);
            if (seq !== state.newsRequestSeq) return;
            if (!res.ok) throw new Error("HTTP Error " + res.status);

            const data = await res.json();
            if (seq !== state.newsRequestSeq) return;
            const rows = Array.isArray(data.data) ? data.data : [];

            const startIndex = state.list.length;
            state.list = isReset ? rows : state.list.concat(rows);
            appendNewsCards(rows, startIndex);
            state.page += 1;

            if (rows.length < effectivePageSize) {
                state.hasMore = false;
                els.loading.textContent = state.list.length ? "- 到底了 -" : "暂无符合条件的新闻";
            } else {
                els.loading.classList.add("hidden");
            }
            renderActiveFilters();
        } catch (err) {
            clearTimeout(timeoutId);
            if (seq !== state.newsRequestSeq) return;
            if (err && err.name === "AbortError") {
                els.loading.innerHTML = '请求超时。<br><button class="btn-link" type="button" data-action="retry-fetch-news">点击重试</button>';
            } else {
                els.loading.innerHTML = "加载失败: " + UI.escapeHtml((err && err.message) || "未知错误") +
                    '<br><button class="btn-link" type="button" data-action="retry-fetch-news">点击重试</button>';
            }
        } finally {
            if (seq === state.newsRequestSeq) {
                state.loading = false;
                state.newsAbortController = null;
            }
        }
    }

    function toggleSummary(id, showFull) {
        const content = document.getElementById("summary-content-" + id);
        const btnExpand = document.getElementById("btn-expand-" + id);
        const btnCollapse = document.getElementById("btn-collapse-" + id);
        if (!content || !btnExpand || !btnCollapse) return;

        if (showFull) {
            content.classList.remove("collapsed");
            btnExpand.classList.add("is-hidden");
            btnCollapse.classList.remove("is-hidden");
        } else {
            content.classList.add("collapsed");
            btnExpand.classList.remove("is-hidden");
            btnCollapse.classList.add("is-hidden");
            const card = content.closest(".news-card");
            if (card) {
                const offsetPosition = card.getBoundingClientRect().top + window.scrollY - 80;
                window.scrollTo({ top: offsetPosition, behavior: "smooth" });
            }
        }
    }

    function renderSummaryHtml(summary, id) {
        const newsId = Number(id || 0);
        if (!summary) {
            return '<div class="summary-placeholder">' +
                "<span>暂无摘要</span>" +
                '<button class="btn-link" type="button" data-action="generate-summary" data-news-id="' + newsId + '">生成摘要</button>' +
            "</div>";
        }

        const safeHtml = UI.sanitizeHtml(summary);
        const textLength = UI.extractPlainText(safeHtml).length;
        if (textLength <= 300) {
            return '<div class="summary-content">' + safeHtml + "</div>" +
                '<div class="summary-actions"><button class="btn-regen" type="button" data-action="generate-summary" data-news-id="' + newsId + '">重新生成摘要</button></div>';
        }
        return '<div id="summary-content-' + newsId + '" class="summary-content collapsed">' + safeHtml + "</div>" +
            '<div class="summary-actions">' +
                '<button id="btn-expand-' + newsId + '" class="btn-link" type="button" data-action="toggle-summary" data-news-id="' + newsId + '" data-expand="true">查看全部</button>' +
                '<button id="btn-collapse-' + newsId + '" class="btn-link is-hidden" type="button" data-action="toggle-summary" data-news-id="' + newsId + '" data-expand="false">收起</button>' +
                '<button class="btn-regen" type="button" data-action="generate-summary" data-news-id="' + newsId + '">重新生成摘要</button>' +
            "</div>";
    }

    async function genSummary(id) {
        const newsId = Number(id || 0);
        if (!newsId || state.isGenerating) return;
        const box = document.getElementById("summary-" + newsId);
        if (!box) return;

        state.isGenerating = true;
        updateRegenButtonsState();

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
            const item = state.list.find(function (i) { return Number(i.id) === newsId; });
            if (item) item.summary = data.summary;
            UI.showToast("摘要已更新", "success");
        } catch (err) {
            UI.showToast("生成失败：" + ((err && err.message) || "请稍后重试"), "error");
            box.innerHTML = originalContent;
        } finally {
            state.isGenerating = false;
            updateRegenButtonsState();
        }
    }

    function updateRegenButtonsState() {
        const btns = document.querySelectorAll(".btn-regen, .summary-placeholder .btn-link");
        btns.forEach(function (btn) {
            btn.disabled = state.isGenerating;
            btn.style.opacity = state.isGenerating ? "0.5" : "1";
            btn.style.cursor = state.isGenerating ? "not-allowed" : "pointer";
        });
    }

    document.addEventListener("click", function (event) {
        const actionEl = event.target.closest("[data-action]");
        if (!actionEl) return;
        const action = actionEl.dataset.action;
        if (action === "retry-fetch-news") {
            fetchNews(state.list.length === 0);
            return;
        }
        if (action === "generate-summary") {
            genSummary(Number(actionEl.dataset.newsId || 0));
            return;
        }
        if (action === "toggle-summary") {
            toggleSummary(Number(actionEl.dataset.newsId || 0), actionEl.dataset.expand === "true");
            return;
        }
        if (action === "open-news-detail") {
            newsModal.open(Number(actionEl.dataset.newsId || 0), { replace: actionEl.dataset.replace === "true" });
        }
    });

    document.addEventListener("keydown", function (event) {
        if (event.key !== "Enter" && event.key !== " ") return;
        const actionEl = event.target.closest('[data-action="open-news-detail"][role="button"]');
        if (!actionEl) return;
        event.preventDefault();
        newsModal.open(Number(actionEl.dataset.newsId || 0));
    });

    init();
})();
