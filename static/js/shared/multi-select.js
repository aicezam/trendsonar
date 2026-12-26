// 本文件提供全站共用的多选下拉组件 MultiSelect（首页、专题页、报告配置弹窗统一复用）。
(function (global) {
    "use strict";

    /**
     * 输入: 容器 ID/元素、占位文案、选项数组 `[{label, value}]`、已选逗号串、变更回调
     * 输出: MultiSelect 组件实例，支持搜索过滤、已选态高亮、ARIA 展开态与 Esc 关闭
     * 作用: 统一地区、来源、领域多选下拉交互，避免不同页面手写重复实现。
     */
    class MultiSelect {
        constructor(containerIdOrElement, placeholder, options, selectedValues, onChange) {
            this.container = typeof containerIdOrElement === "string"
                ? document.getElementById(containerIdOrElement)
                : containerIdOrElement;
            this.placeholder = placeholder || "";
            this.options = Array.isArray(options) ? options : [];
            this.selected = new Set(
                selectedValues
                    ? String(selectedValues).split(",").filter(function (x) { return x && x !== "all"; })
                    : []
            );
            this.onChange = typeof onChange === "function" ? onChange : function () {};
            this.trigger = null;
            this.dropdown = null;
            this.render();
        }

        render() {
            if (!this.container) return;
            this.container.innerHTML = "";

            const trigger = document.createElement("button");
            trigger.type = "button";
            trigger.className = "ms-trigger";
            trigger.setAttribute("aria-haspopup", "listbox");
            trigger.setAttribute("aria-expanded", "false");
            this.trigger = trigger;
            this.updateTriggerText(trigger);

            trigger.onclick = (e) => {
                e.stopPropagation();
                this.toggleDropdown();
            };
            trigger.onkeydown = (e) => {
                if (e.key === "Escape") {
                    this.closeDropdown();
                }
            };
            this.container.appendChild(trigger);

            const dropdown = document.createElement("div");
            dropdown.className = "ms-dropdown";
            dropdown.setAttribute("role", "listbox");
            dropdown.setAttribute("aria-multiselectable", "true");
            this.dropdown = dropdown;

            if (this.options.length > 6) {
                const searchBox = document.createElement("div");
                searchBox.className = "ms-search";
                const input = document.createElement("input");
                input.type = "search";
                input.placeholder = "搜索选项...";
                input.onclick = (e) => e.stopPropagation();
                input.onkeydown = (e) => {
                    if (e.key === "Escape") {
                        e.stopPropagation();
                        this.closeDropdown();
                        trigger.focus();
                    }
                };
                input.oninput = (e) => {
                    const term = String(e.target.value || "").toLowerCase();
                    dropdown.querySelectorAll(".ms-option").forEach(function (opt) {
                        const txt = String(opt.textContent || "").toLowerCase();
                        opt.style.display = txt.includes(term) ? "flex" : "none";
                    });
                };
                searchBox.appendChild(input);
                dropdown.appendChild(searchBox);
            }

            if (this.options.length === 0) {
                const empty = document.createElement("div");
                empty.className = "ms-option";
                empty.textContent = "暂无可选项";
                dropdown.appendChild(empty);
            } else {
                this.options.forEach((opt) => {
                    const row = document.createElement("label");
                    row.className = "ms-option";

                    const cb = document.createElement("input");
                    cb.type = "checkbox";
                    cb.checked = this.selected.has(opt.value);

                    row.onclick = (e) => e.stopPropagation();
                    cb.onchange = () => {
                        if (cb.checked) this.selected.add(opt.value);
                        else this.selected.delete(opt.value);
                        this.updateTriggerText(trigger);
                        this.onChange(this.getValue());
                    };

                    row.appendChild(cb);
                    row.appendChild(document.createTextNode(opt.label));
                    dropdown.appendChild(row);
                });
            }

            this.container.appendChild(dropdown);
        }

        getValue() {
            return Array.from(this.selected).join(",");
        }

        updateTriggerText(el) {
            const target = el || this.trigger;
            if (!target) return;
            target.classList.toggle("has-value", this.selected.size > 0);
            if (this.selected.size === 0) {
                target.textContent = this.placeholder;
            } else if (this.selected.size === 1) {
                const val = Array.from(this.selected)[0];
                const opt = this.options.find(function (o) { return o.value === val; });
                target.textContent = opt ? opt.label : val;
            } else {
                target.textContent = this.placeholder + " (" + this.selected.size + ")";
            }
        }

        closeDropdown() {
            if (this.dropdown) this.dropdown.classList.remove("show");
            if (this.trigger) this.trigger.setAttribute("aria-expanded", "false");
        }

        toggleDropdown() {
            const current = this.dropdown;
            const willOpen = Boolean(current && !current.classList.contains("show"));
            document.querySelectorAll(".ms-dropdown.show").forEach(function (d) {
                if (d !== current) {
                    d.classList.remove("show");
                    const prevTrigger = d.parentElement && d.parentElement.querySelector(".ms-trigger");
                    if (prevTrigger) prevTrigger.setAttribute("aria-expanded", "false");
                }
            });
            if (current) current.classList.toggle("show", willOpen);
            if (this.trigger) this.trigger.setAttribute("aria-expanded", String(willOpen));
        }

        updateSelected(newValString) {
            this.selected = new Set(
                newValString
                    ? String(newValString).split(",").filter(function (x) { return x && x !== "all"; })
                    : []
            );
            this.render();
        }
    }

    global.MultiSelect = MultiSelect;
})(window);
