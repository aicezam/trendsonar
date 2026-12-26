// 本文件承载管理后台的提示词管理与智能体工具管理模块，提供防 XSS 渲染与防连点提交。
(function (global) {
    "use strict";

    const UI = global.TrendSonarUI;

    const AGENT_TOOL_EXAMPLES = {
        searxng: {
            name: "searxng_search",
            title: "SearXNG 网页搜索",
            description: "调用 SearXNG /search 接口检索公开网页结果，适合补充外部资料。需要将 base_url 改成你的 SearXNG 服务地址。",
            parameters: {
                q: { type: "string", default: "TrendSonar 新闻", description: "搜索关键词或自然语言问题" },
                base_url: { type: "string", default: "https://searx.example.com", description: "SearXNG 服务根地址（内网地址需在 SSRF_ALLOWLIST 显式放行）" },
                language: { type: "string", default: "zh-CN", description: "搜索语言，例如 zh-CN、en" },
                categories: { type: "string", default: "general", description: "搜索分类，例如 general、news、science" },
                time_range: { type: "string", default: "", description: "可选时间范围：day、week、month、year；留空不限制" },
                limit: { type: "integer", default: 5, description: "返回结果数量上限" }
            },
            executor: {
                type: "http",
                method: "GET",
                url: "{base_url}/search",
                query: { q: "{q}", format: "json", language: "{language}", categories: "{categories}", time_range: "{time_range}" },
                result_path: "results",
                item_fields: ["title", "url", "content", "engine", "publishedDate"],
                limit: 5,
                timeout: 20
            },
            prompt_hint: [
                "执行方式：",
                "- 使用 HTTP GET 请求 {base_url}/search。",
                "- 查询参数至少包含 q={q}、format=json、language={language}、categories={categories}。",
                "- 如果 time_range 不为空，附加 time_range={time_range}。",
                "- 从 JSON 响应的 results 数组取前 limit 条。",
                "",
                "返回字段：",
                "- title：结果标题",
                "- url：结果链接",
                "- content：摘要文本",
                "- engine：来源搜索引擎",
                "- publishedDate：发布时间（如果有）",
                "",
                "使用规则：",
                "- 只依据返回结果回答，不要把搜索结果当成已核实新闻。",
                "- 引用外部网页时保留 url。",
                "- 如果 SearXNG 不可用或结果为空，说明没有查到。"
            ].join("\n")
        }
    };

    /**
     * 输入: `{ setStatus }` 状态栏更新函数
     * 输出: 提示词与智能体工具控制器
     * 作用: 封装管理后台“提示词”和“工具”两个页签的全部状态、弹窗和接口调用。
     */
    function createAdminToolsController(deps) {
        const setStatus = deps && typeof deps.setStatus === "function" ? deps.setStatus : function () {};

        let allPrompts = {};
        let activePromptGroup = "全部";
        let agentToolsData = { builtin_tools: [], custom_tools: [] };
        const agentToolTestArgs = {};

        async function loadPrompts() {
            const statusEl = document.getElementById("adminStatus");
            setStatus(statusEl, "加载提示词中...", "");
            try {
                const resp = await fetch("/api/system/prompts", { method: "GET", cache: "no-store" });
                if (!resp.ok) {
                    const err = await resp.json().catch(function () { return {}; });
                    setStatus(statusEl, err.detail || "加载提示词失败", "error");
                    return;
                }
                allPrompts = await resp.json();
                renderPromptGroups();
                renderPrompts();
                setStatus(statusEl, "提示词加载完成", "ok");
            } catch (e) {
                setStatus(statusEl, "加载提示词失败: " + ((e && e.message) || e), "error");
            }
        }

        function renderPromptGroups() {
            const groups = new Set(["全部"]);
            Object.values(allPrompts).forEach(function (p) {
                groups.add(p && p.group ? p.group : "未分类");
            });

            const container = document.getElementById("promptsGroups");
            if (!container) return;
            container.innerHTML = "";

            const sortedGroups = Array.from(groups).sort(function (a, b) {
                if (a === "全部") return -1;
                if (b === "全部") return 1;
                return a.localeCompare(b);
            });

            sortedGroups.forEach(function (g) {
                const btn = document.createElement("div");
                btn.className = "admin-subtab" + (g === activePromptGroup ? " active" : "");
                btn.textContent = g;
                btn.onclick = function () {
                    activePromptGroup = g;
                    renderPromptGroups();
                    renderPrompts();
                };
                container.appendChild(btn);
            });
        }

        function renderPrompts() {
            const grid = document.getElementById("promptsGrid");
            if (!grid) return;
            grid.innerHTML = "";

            const keys = Object.keys(allPrompts).sort();
            keys.forEach(function (key) {
                const item = allPrompts[key] || {};
                const itemGroup = item.group || "未分类";
                if (activePromptGroup !== "全部" && itemGroup !== activePromptGroup) return;

                const card = document.createElement("div");
                card.className = "prompt-card";
                card.innerHTML =
                    "<h4>" + UI.escapeHtml(item.title || key) + ' <span class="prompt-key">(' + UI.escapeHtml(key) + ")</span></h4>" +
                    '<div class="prompt-group-name">' + UI.escapeHtml(itemGroup) + "</div>" +
                    "<p>" + UI.escapeHtml(item.description || "暂无描述") + "</p>" +
                    '<div class="prompt-actions">' +
                        '<button class="admin-btn small" type="button" data-action="edit-prompt" data-prompt-key="' + UI.escapeHtml(key) + '">编辑</button>' +
                    "</div>";
                grid.appendChild(card);
            });
        }

        function editPrompt(key) {
            const item = allPrompts[key];
            if (!item) return;
            document.getElementById("editPromptKey").value = key;
            document.getElementById("editPromptTitle").value = item.title || "";
            document.getElementById("editPromptDesc").textContent = item.description || "";
            document.getElementById("editPromptSystem").value = item.system_prompt || "";
            document.getElementById("editPromptUser").value = item.user_prompt || "";
            document.getElementById("modalTitle").textContent = "编辑提示词 - " + (item.title || key);
            document.getElementById("promptModal").classList.remove("is-hidden");
        }

        function closePromptModal() {
            const modal = document.getElementById("promptModal");
            if (modal) modal.classList.add("is-hidden");
        }

        async function savePrompt(triggerBtn) {
            const key = document.getElementById("editPromptKey")?.value || "";
            if (!key) return;
            const systemPrompt = document.getElementById("editPromptSystem")?.value || "";
            const userPrompt = document.getElementById("editPromptUser")?.value || "";
            const statusEl = document.getElementById("adminStatus");

            return UI.withBusyButton(triggerBtn, async function () {
                setStatus(statusEl, "保存提示词中...", "");
                try {
                    const resp = await fetch("/api/system/prompts/" + encodeURIComponent(key), {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ system_prompt: systemPrompt, user_prompt: userPrompt })
                    });
                    if (!resp.ok) {
                        const err = await resp.json().catch(function () { return {}; });
                        setStatus(statusEl, err.detail || "保存失败", "error");
                        UI.showToast("保存失败：" + (err.detail || "未知错误"), "error");
                        return;
                    }
                    const resData = await resp.json();
                    if (resData.data) allPrompts[key] = resData.data;
                    closePromptModal();
                    setStatus(statusEl, "提示词保存成功", "ok");
                    UI.showToast("提示词已保存并生效", "success");
                } catch (e) {
                    setStatus(statusEl, "保存失败: " + ((e && e.message) || e), "error");
                    UI.showToast("保存失败：" + ((e && e.message) || e), "error");
                }
            }, "保存中...");
        }

        async function openAgentPromptEditor() {
            if (!Object.keys(allPrompts || {}).length) {
                await loadPrompts();
            }
            if (allPrompts.agent_system) {
                editPrompt("agent_system");
                return;
            }
            setStatus(document.getElementById("adminStatus"), "未找到 agent_system 提示词，请检查默认提示词配置。", "error");
        }

        async function loadAgentTools() {
            const statusEl = document.getElementById("adminStatus");
            setStatus(statusEl, "加载工具中...", "");
            try {
                const resp = await fetch("/api/admin/agent_tools", { method: "GET", cache: "no-store" });
                if (!resp.ok) {
                    const data = await resp.json().catch(function () { return {}; });
                    setStatus(statusEl, data.detail || "工具加载失败", "error");
                    return;
                }
                agentToolsData = await resp.json();
                renderAgentTools();
                setStatus(statusEl, "工具加载完成，共 " + (agentToolsData.total || 0) + " 个。", "ok");
            } catch (e) {
                setStatus(statusEl, "工具加载失败: " + ((e && e.message) || e), "error");
            }
        }

        function getAllAgentTools() {
            const builtin = Array.isArray(agentToolsData.builtin_tools) ? agentToolsData.builtin_tools : [];
            const custom = Array.isArray(agentToolsData.custom_tools) ? agentToolsData.custom_tools : [];
            return builtin.concat(custom);
        }

        function getAgentToolByName(name) {
            return getAllAgentTools().find(function (item) { return item.name === name; });
        }

        function renderAgentToolCard(tool) {
            const name = String(tool.name || "");
            const safeName = UI.escapeHtml(name);
            const params = tool.parameters && typeof tool.parameters === "object" ? tool.parameters : {};
            const paramText = Object.keys(params).length ? Object.keys(params).join("、") : "无参数";
            const kind = tool.kind === "custom" ? "自定义" : "内置";
            const safeToTest = tool.safe_to_test !== false;
            const executor = tool.executor && typeof tool.executor === "object" ? tool.executor : {};
            const executorText = tool.kind === "custom"
                ? ("执行器：" + (executor.type ? UI.escapeHtml(String(executor.type).toUpperCase()) : "未配置"))
                : "";
            return '<div class="prompt-card tool-card">' +
                "<h4>" + UI.escapeHtml(tool.title || name) + ' <span class="prompt-key">(' + safeName + ")</span></h4>" +
                '<div class="prompt-group-name">' + kind + "工具 · " + (tool.enabled === false ? "停用" : "启用") + "</div>" +
                "<p>" + UI.escapeHtml(tool.description || "暂无描述") + "</p>" +
                '<div class="tool-param-line">参数：' + UI.escapeHtml(paramText) + "</div>" +
                (executorText ? '<div class="tool-param-line">' + executorText + "</div>" : "") +
                '<div class="prompt-actions">' +
                    '<button class="admin-btn small" type="button" data-action="open-agent-tool-test" data-tool-name="' + safeName + '">' + (safeToTest ? "测试" : "查看") + "</button>" +
                    (tool.kind === "custom"
                        ? '<button class="admin-btn small" type="button" data-action="open-agent-tool-modal" data-tool-name="' + safeName + '">编辑</button>' +
                          '<button class="admin-btn danger small" type="button" data-action="delete-agent-tool" data-tool-name="' + safeName + '">删除</button>'
                        : "") +
                "</div>" +
            "</div>";
        }

        function renderAgentTools() {
            const grid = document.getElementById("agentToolsGrid");
            if (!grid) return;
            const tools = getAllAgentTools();
            if (!tools.length) {
                grid.innerHTML = '<div class="source-empty">暂无工具配置。</div>';
                return;
            }
            grid.innerHTML = tools.map(renderAgentToolCard).join("");
        }

        function buildDefaultToolArgs(tool) {
            const args = {};
            const params = tool && tool.parameters && typeof tool.parameters === "object" ? tool.parameters : {};
            Object.entries(params).forEach(function (entry) {
                const key = entry[0];
                const meta = entry[1];
                if (meta && typeof meta === "object" && "default" in meta) args[key] = meta.default;
            });
            if (tool && tool.name === "search_news" && !args.q) args.q = "热点";
            if (tool && tool.name === "get_news_detail" && !args.news_id) args.news_id = 1;
            if (tool && tool.name === "get_topic_detail" && !args.topic_id) args.topic_id = 1;
            if (tool && tool.name === "get_term_analysis" && !args.term) args.term = "中国";
            if (tool && tool.name === "web_search" && !args.q) args.q = "TrendSonar 新闻";
            if (tool && tool.name === "web_crawl_page" && !args.url) args.url = "https://example.com";
            if (tool && tool.name === "generate_news_image") {
                if (!args.title) args.title = "TrendSonar 新闻图片";
                if (!args.body) args.body = "这里是一段用于测试图片生成工具的新闻摘要。";
            }
            return args;
        }

        function openAgentToolTest(name) {
            const tool = getAgentToolByName(name);
            const output = document.getElementById("agentToolTestOutput");
            if (!tool || !output) return;
            const args = agentToolTestArgs[name] || buildDefaultToolArgs(tool);
            agentToolTestArgs[name] = args;
            output.classList.remove("is-hidden");
            output.innerHTML =
                '<div class="tool-test-head">' +
                    "<strong>" + UI.escapeHtml(tool.title || name) + "</strong>" +
                    "<span>" + UI.escapeHtml(name) + "</span>" +
                "</div>" +
                '<textarea id="agentToolTestArgs" class="admin-textarea" rows="8">' + UI.escapeHtml(JSON.stringify(args, null, 2)) + "</textarea>" +
                '<div class="tool-test-actions">' +
                    '<button class="admin-btn primary" type="button" data-action="run-agent-tool-test" data-tool-name="' + UI.escapeHtml(name) + '">' + (tool.safe_to_test === false ? "查看限制" : "运行测试") + "</button>" +
                "</div>" +
                '<pre id="agentToolTestResult" class="tool-test-result"></pre>';
            output.scrollIntoView({ behavior: "smooth", block: "nearest" });
        }

        async function runAgentToolTest(name, triggerBtn) {
            const resultEl = document.getElementById("agentToolTestResult");
            const argsEl = document.getElementById("agentToolTestArgs");
            if (!resultEl || !argsEl) return;
            let args = {};
            try {
                args = JSON.parse(argsEl.value || "{}");
            } catch (e) {
                resultEl.textContent = "参数不是合法 JSON: " + e.message;
                return;
            }
            agentToolTestArgs[name] = args;
            return UI.withBusyButton(triggerBtn, async function () {
                resultEl.textContent = "测试中...";
                try {
                    const resp = await fetch("/api/admin/agent_tools/test", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ name: name, args: args })
                    });
                    const data = await resp.json().catch(function () { return {}; });
                    resultEl.textContent = JSON.stringify(data, null, 2);
                } catch (e) {
                    resultEl.textContent = "测试请求失败: " + ((e && e.message) || e);
                }
            }, "测试中...");
        }

        function updateAgentToolExamplePanel(visible) {
            const panel = document.getElementById("agentToolExamplePanel");
            const code = document.getElementById("agentToolExampleCode");
            if (!panel || !code) return;
            panel.classList.toggle("is-hidden", !visible);
            code.textContent = JSON.stringify(Object.assign({}, AGENT_TOOL_EXAMPLES.searxng, { enabled: true }), null, 2);
        }

        function openAgentToolModal(name) {
            const tool = name ? getAgentToolByName(name) : null;
            document.getElementById("agentToolModalTitle").textContent = tool ? "编辑工具" : "新增工具";
            document.getElementById("agentToolName").value = (tool && tool.name) || "";
            document.getElementById("agentToolName").readOnly = Boolean(tool);
            document.getElementById("agentToolTitle").value = (tool && tool.title) || "";
            document.getElementById("agentToolDescription").value = (tool && tool.description) || "";
            document.getElementById("agentToolParameters").value = JSON.stringify((tool && tool.parameters) || {}, null, 2);
            document.getElementById("agentToolExecutor").value = JSON.stringify((tool && tool.executor) || {}, null, 2);
            document.getElementById("agentToolPromptHint").value = (tool && tool.prompt_hint) || "";
            document.getElementById("agentToolEnabled").checked = !tool || tool.enabled !== false;
            updateAgentToolExamplePanel(!tool);
            document.getElementById("agentToolModal").classList.remove("is-hidden");
        }

        function fillAgentToolExample(key) {
            const example = AGENT_TOOL_EXAMPLES[key];
            if (!example) return;
            document.getElementById("agentToolName").value = example.name;
            document.getElementById("agentToolTitle").value = example.title;
            document.getElementById("agentToolDescription").value = example.description;
            document.getElementById("agentToolParameters").value = JSON.stringify(example.parameters, null, 2);
            document.getElementById("agentToolExecutor").value = JSON.stringify(example.executor, null, 2);
            document.getElementById("agentToolPromptHint").value = example.prompt_hint;
            document.getElementById("agentToolEnabled").checked = true;
        }

        function closeAgentToolModal() {
            const modal = document.getElementById("agentToolModal");
            if (modal) modal.classList.add("is-hidden");
        }

        async function saveAgentTool(triggerBtn) {
            const statusEl = document.getElementById("adminStatus");
            let parameters = {};
            let executor = {};
            try {
                parameters = JSON.parse(document.getElementById("agentToolParameters")?.value || "{}");
            } catch (e) {
                UI.showToast("参数 JSON 不合法：" + e.message, "error");
                return;
            }
            try {
                executor = JSON.parse(document.getElementById("agentToolExecutor")?.value || "{}");
            } catch (e) {
                UI.showToast("执行器 JSON 不合法：" + e.message, "error");
                return;
            }
            const payload = {
                name: document.getElementById("agentToolName")?.value || "",
                title: document.getElementById("agentToolTitle")?.value || "",
                description: document.getElementById("agentToolDescription")?.value || "",
                parameters: parameters,
                executor: executor,
                prompt_hint: document.getElementById("agentToolPromptHint")?.value || "",
                enabled: Boolean(document.getElementById("agentToolEnabled")?.checked)
            };

            return UI.withBusyButton(triggerBtn, async function () {
                setStatus(statusEl, "保存工具中...", "");
                try {
                    const resp = await fetch("/api/admin/agent_tools/custom", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify(payload)
                    });
                    const data = await resp.json().catch(function () { return {}; });
                    if (!resp.ok) {
                        setStatus(statusEl, data.detail || "工具保存失败", "error");
                        return;
                    }
                    closeAgentToolModal();
                    setStatus(statusEl, "工具已保存", "ok");
                    UI.showToast("工具已保存", "success");
                    await loadAgentTools();
                } catch (e) {
                    setStatus(statusEl, "工具保存失败: " + ((e && e.message) || e), "error");
                }
            }, "保存中...");
        }

        async function deleteAgentTool(name, triggerBtn) {
            const ok = await UI.showConfirm({
                title: "删除自定义工具",
                message: "确定删除这个自定义工具吗？删除后智能体将无法调用该工具。",
                confirmText: "确认删除",
                danger: true
            });
            if (!ok) return;
            const statusEl = document.getElementById("adminStatus");
            return UI.withBusyButton(triggerBtn, async function () {
                try {
                    const resp = await fetch("/api/admin/agent_tools/custom/" + encodeURIComponent(name), { method: "DELETE" });
                    if (!resp.ok) {
                        const data = await resp.json().catch(function () { return {}; });
                        setStatus(statusEl, data.detail || "删除失败", "error");
                        UI.showToast(data.detail || "删除失败", "error");
                        return;
                    }
                    setStatus(statusEl, "工具已删除", "ok");
                    UI.showToast("工具已删除", "success");
                    await loadAgentTools();
                } catch (e) {
                    setStatus(statusEl, "删除失败: " + ((e && e.message) || e), "error");
                    UI.showToast("删除失败：" + ((e && e.message) || e), "error");
                }
            }, "删除中...");
        }

        return {
            loadPrompts: loadPrompts,
            editPrompt: editPrompt,
            closePromptModal: closePromptModal,
            savePrompt: savePrompt,
            openAgentPromptEditor: openAgentPromptEditor,
            loadAgentTools: loadAgentTools,
            openAgentToolTest: openAgentToolTest,
            runAgentToolTest: runAgentToolTest,
            openAgentToolModal: openAgentToolModal,
            fillAgentToolExample: fillAgentToolExample,
            closeAgentToolModal: closeAgentToolModal,
            saveAgentTool: saveAgentTool,
            deleteAgentTool: deleteAgentTool
        };
    }

    global.TrendSonarAdminTools = {
        create: createAdminToolsController
    };
})(window);
