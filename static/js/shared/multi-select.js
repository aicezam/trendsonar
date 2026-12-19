// 本文件提供首页与专题页共用的多选下拉组件 MultiSelect。
(function (global) {
    "use strict";

    /**
     * 输入: 容器 ID/元素、占位文案、选项数组 `[{label, value}]`、已选逗号串、变更回调
     * 输出: MultiSelect 组件实例
     * 作用: 统一地区与来源多选下拉交互，避免首页与专题页重复实现。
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
            this.dropdown = null;
            this.render();
        }

        render() {
            if (!this.container) return;
            this.container.innerHTML = "";

            const trigger = document.createElement("div");
            trigger.className = "ms-trigger";
            trigger.setAttribute("role", "button");
            trigger.tabIndex = 0;
            this.updateTriggerText(trigger);
            trigger.onclick = (e) => {
                e.stopPropagation();
                this.toggleDropdown();
            };
            trigger.onkeydown = (e) => {
                if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    e.stopPropagation();
                    this.toggleDropdown();
                }
            };
            this.container.appendChild(trigger);

            const dropdown = document.createElement("div");
            dropdown.className = "ms-dropdown";
            this.dropdown = dropdown;

            if (this.options.length > 8) {
                const searchBox = document.createElement("div");
                searchBox.className = "ms-search";
                const input = document.createElement("input");
                input.placeholder = "搜索...";
                input.onclick = (e) => e.stopPropagation();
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

            this.options.forEach((opt) => {
                const row = document.createElement("div");
                row.className = "ms-option";

                const cb = document.createElement("input");
                cb.type = "checkbox";
                cb.checked = this.selected.has(opt.value);

                row.onclick = (e) => {
                    e.stopPropagation();
                    if (this.selected.has(opt.value)) this.selected.delete(opt.value);
                    else this.selected.add(opt.value);
                    cb.checked = this.selected.has(opt.value);
                    this.updateTriggerText(trigger);
                    this.onChange(Array.from(this.selected).join(","));
                };

                cb.onclick = (e) => {
                    e.stopPropagation();
                    if (e.target.checked) this.selected.add(opt.value);
                    else this.selected.delete(opt.value);
                    this.updateTriggerText(trigger);
                    this.onChange(Array.from(this.selected).join(","));
                };

                row.appendChild(cb);
                row.appendChild(document.createTextNode(opt.label));
                dropdown.appendChild(row);
            });

            this.container.appendChild(dropdown);
        }

        updateTriggerText(el) {
            if (this.selected.size === 0) {
                el.textContent = this.placeholder;
            } else if (this.selected.size === 1) {
                const val = Array.from(this.selected)[0];
                const opt = this.options.find(function (o) { return o.value === val; });
                el.textContent = opt ? opt.label : val;
            } else {
                el.textContent = this.placeholder + " (" + this.selected.size + ")";
            }
        }

        toggleDropdown() {
            const current = this.dropdown;
            document.querySelectorAll(".ms-dropdown.show").forEach(function (d) {
                if (d !== current) d.classList.remove("show");
            });
            if (current) current.classList.toggle("show");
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
