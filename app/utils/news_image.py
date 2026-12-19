# 本文件用于将新闻文字渲染为可访问的 PNG 图片卡片，并管理字体缓存与过期清理。

from __future__ import annotations

import hashlib
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


BASE_DIR = Path(__file__).resolve().parents[2]
GENERATED_IMAGE_DIR = BASE_DIR / "static" / "generated" / "agent_images"
GENERATED_IMAGE_URL_PREFIX = "/static/generated/agent_images"
MAX_IMAGE_TEXT_CHARS = 1200
MAX_CACHED_IMAGES = 300
IMAGE_TTL_SECONDS = 7 * 24 * 3600
THEMES: dict[str, dict[str, tuple[int, int, int]]] = {
    "default": {
        "bg": (246, 247, 249),
        "panel": (255, 255, 255),
        "title": (22, 28, 36),
        "text": (58, 67, 80),
        "muted": (120, 130, 145),
        "accent": (31, 111, 235),
        "line": (224, 229, 236),
    },
    "dark": {
        "bg": (24, 28, 35),
        "panel": (34, 40, 50),
        "title": (242, 246, 250),
        "text": (207, 216, 228),
        "muted": (145, 156, 172),
        "accent": (98, 169, 255),
        "line": (64, 73, 88),
    },
    "warm": {
        "bg": (248, 246, 240),
        "panel": (255, 255, 252),
        "title": (31, 32, 34),
        "text": (72, 70, 66),
        "muted": (135, 124, 108),
        "accent": (195, 75, 45),
        "line": (230, 224, 214),
    },
}


@lru_cache(maxsize=1)
def _font_candidates() -> tuple[Path, ...]:
    """
    输入:
    - 无

    输出:
    - 可能存在的中文字体路径元组（带进程级缓存，避免每次生成反复全盘扫描）

    作用:
    - 兼容 Windows 与 Debian 容器，优先选择能显示中文的字体。
    """

    names = [
        "NotoSansSC-VF.ttf",
        "Noto Sans SC (TrueType).otf",
        "Noto Sans CJK SC Regular.otf",
        "NotoSansCJK-Regular.ttc",
        "SourceHanSansSC-Regular.otf",
        "msyh.ttc",
        "simhei.ttf",
        "simsun.ttc",
        "DejaVuSans.ttf",
    ]
    roots = [
        Path("C:/Windows/Fonts"),
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
    ]
    candidates: list[Path] = []
    project_font = BASE_DIR / "font.ttf"
    if project_font.exists():
        candidates.append(project_font)
    for root in roots:
        if not root.exists():
            continue
        for name in names:
            direct = root / name
            if direct.exists():
                candidates.append(direct)
        for path in root.rglob("*"):
            if path.suffix.lower() in {".ttf", ".otf", ".ttc"} and any(
                key in path.name.lower()
                for key in ("noto", "sourcehan", "msyh", "simhei", "simsun", "wqy", "dejavu")
            ):
                candidates.append(path)
    return tuple(dict.fromkeys(candidates))


@lru_cache(maxsize=32)
def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """加载并缓存指定字号的 Pillow 字体对象。"""

    candidates = list(_font_candidates())
    if bold:
        candidates = sorted(
            candidates,
            key=lambda path: 0 if any(key in path.name.lower() for key in ("bold", "bd", "medium")) else 1,
        )
    for path in candidates:
        try:
            return ImageFont.truetype(str(path), size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> int:
    """支持按像素宽度对中英文混排文本测量。"""

    if not text:
        return 0
    box = draw.textbbox((0, 0), text, font=font)
    return int(box[2] - box[0])


def _truncate_line_with_ellipsis(
    draw: ImageDraw.ImageDraw,
    line: str,
    font: ImageFont.ImageFont,
    max_width: int,
) -> str:
    """按实际像素宽度逐字截断并拼接省略号，彻底避免中文无空格字符串被 textwrap.shorten 清空。"""

    ellipsis = "..."
    cleaned = line.rstrip("。；，、 ")
    while cleaned and _text_width(draw, cleaned + ellipsis, font) > max_width:
        cleaned = cleaned[:-1]
    return (cleaned + ellipsis) if cleaned else ellipsis


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
    max_lines: int,
) -> list[str]:
    """
    输入:
    - `draw`: 绘制对象
    - `text`: 原始文本（保留显式换行符分段）
    - `font`: 字体
    - `max_width`: 每行最大像素宽度
    - `max_lines`: 最大行数

    输出:
    - 换行且仅在真实超限时添加省略号的文本行列表

    作用:
    - 保留段落换行并避免中文文本被误截断或溢出图片边界。
    """

    if max_lines <= 0:
        return []

    raw_paragraphs = str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    paragraphs = [" ".join(part.split()) for part in raw_paragraphs]
    paragraphs = [part for part in paragraphs if part]
    if not paragraphs:
        return []

    all_lines: list[str] = []
    for paragraph in paragraphs:
        current = ""
        for char in paragraph:
            candidate = current + char
            if current and _text_width(draw, candidate, font) > max_width:
                all_lines.append(current)
                current = char
            else:
                current = candidate
        if current:
            all_lines.append(current)

    if len(all_lines) <= max_lines:
        return all_lines

    clipped = all_lines[:max_lines]
    clipped[-1] = _truncate_line_with_ellipsis(draw, clipped[-1], font, max_width)
    return clipped


def _cleanup_generated_images() -> None:
    """清理过期和超出数量上限的生成图片，防止静态目录磁盘持续膨胀。"""

    if not GENERATED_IMAGE_DIR.exists():
        return
    try:
        now = time.time()
        files = sorted(
            (p for p in GENERATED_IMAGE_DIR.glob("news_card_*.png") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for idx, file_path in enumerate(files):
            try:
                if idx >= MAX_CACHED_IMAGES or (now - file_path.stat().st_mtime) > IMAGE_TTL_SECONDS:
                    file_path.unlink(missing_ok=True)
            except OSError:
                continue
    except Exception:
        pass


def generate_news_text_image(
    *,
    title: str,
    body: str = "",
    source: str = "",
    time_label: str = "",
    footer: str = "TrendSonar",
    theme: str = "default",
    width: int = 1200,
    height: int = 675,
) -> dict[str, Any]:
    """
    输入:
    - `title`: 图片主标题
    - `body`: 正文或摘要
    - `source`/`time_label`: 来源与时间
    - `footer`: 页脚文字
    - `theme`: 主题名称
    - `width`/`height`: 图片尺寸

    输出:
    - 图片 URL 和渲染元信息（不对外暴露服务器绝对路径）

    作用:
    - 将新闻文字生成适合分享或插入回复的 PNG 图片，支持按内容去重缓存与动态行数计算防止正文覆盖页脚。
    """

    safe_width = max(800, min(int(width or 1200), 1800))
    safe_height = max(450, min(int(height or 675), 1400))
    theme_key = str(theme or "default").lower()
    palette = THEMES.get(theme_key, THEMES["default"])
    clean_title = " ".join(str(title or "").split())[:220] or "新闻卡片"
    raw_body = str(body or "").replace("\r\n", "\n").replace("\r", "\n")[:MAX_IMAGE_TEXT_CHARS].strip()
    clean_source = " ".join(str(source or "").split())[:80]
    clean_time = " ".join(str(time_label or "").split())[:80]
    clean_footer = " ".join(str(footer or "TrendSonar").split())[:80]

    # 按渲染内容生成确定性缓存键，相同内容复用已有文件
    cache_seed = f"{clean_title}|{raw_body}|{clean_source}|{clean_time}|{clean_footer}|{theme_key}|{safe_width}x{safe_height}"
    digest = hashlib.sha1(cache_seed.encode("utf-8")).hexdigest()[:14]
    filename = f"news_card_{digest}.png"
    GENERATED_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    output_path = GENERATED_IMAGE_DIR / filename

    if output_path.exists():
        try:
            output_path.touch()
        except OSError:
            pass
        return {
            "ok": True,
            "url": f"{GENERATED_IMAGE_URL_PREFIX}/{filename}",
            "width": safe_width,
            "height": safe_height,
            "title": clean_title,
            "cached": True,
        }

    image = Image.new("RGB", (safe_width, safe_height), palette["bg"])
    draw = ImageDraw.Draw(image)

    margin = int(safe_width * 0.07)
    panel_box = (margin, margin, safe_width - margin, safe_height - margin)
    draw.rounded_rectangle(panel_box, radius=20, fill=palette["panel"], outline=palette["line"], width=2)

    accent_x = panel_box[0] + 34
    accent_y = panel_box[1] + 38
    draw.rounded_rectangle((accent_x, accent_y, accent_x + 96, accent_y + 8), radius=4, fill=palette["accent"])

    title_size = max(38, int(safe_width * 0.044))
    body_size = max(23, int(safe_width * 0.025))
    meta_size = max(18, int(safe_width * 0.018))
    footer_size = max(17, int(safe_width * 0.017))

    title_font = _load_font(title_size, bold=True)
    body_font = _load_font(body_size, bold=False)
    meta_font = _load_font(meta_size, bold=False)
    footer_font = _load_font(footer_size, bold=False)

    title_line_h = int(getattr(title_font, "size", title_size) * 1.24)
    body_line_h = int(getattr(body_font, "size", body_size) * 1.55)
    meta_line_h = int(getattr(meta_font, "size", meta_size) * 1.8)

    footer_y = panel_box[3] - 54
    body_bottom_limit = footer_y - 34

    content_width = panel_box[2] - panel_box[0] - 72
    cursor_y = accent_y + 36
    title_lines = _wrap_text(draw, clean_title, title_font, content_width, 3)
    for line in title_lines:
        draw.text((panel_box[0] + 36, cursor_y), line, font=title_font, fill=palette["title"])
        cursor_y += title_line_h

    meta_parts = [part for part in (clean_source, clean_time) if part]
    if meta_parts:
        cursor_y += 12
        draw.text((panel_box[0] + 36, cursor_y), " / ".join(meta_parts), font=meta_font, fill=palette["muted"])
        cursor_y += meta_line_h
    else:
        cursor_y += 28

    if raw_body and cursor_y + 28 + body_line_h <= body_bottom_limit:
        draw.line((panel_box[0] + 36, cursor_y, panel_box[2] - 36, cursor_y), fill=palette["line"], width=2)
        cursor_y += 28
        available_lines = min(8, max(1, (body_bottom_limit - cursor_y) // max(1, body_line_h)))
        body_lines = _wrap_text(draw, raw_body, body_font, content_width, available_lines)
        for line in body_lines:
            if cursor_y + body_line_h > body_bottom_limit + 6:
                break
            draw.text((panel_box[0] + 36, cursor_y), line, font=body_font, fill=palette["text"])
            cursor_y += body_line_h

    draw.line((panel_box[0] + 36, footer_y - 20, panel_box[2] - 36, footer_y - 20), fill=palette["line"], width=1)
    draw.text((panel_box[0] + 36, footer_y), clean_footer, font=footer_font, fill=palette["muted"])

    image.save(output_path, format="PNG", optimize=True)
    _cleanup_generated_images()

    return {
        "ok": True,
        "url": f"{GENERATED_IMAGE_URL_PREFIX}/{filename}",
        "width": safe_width,
        "height": safe_height,
        "title": clean_title,
        "cached": False,
    }
