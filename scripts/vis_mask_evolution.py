from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np


def to_pil(img_np):
    return Image.fromarray(img_np)


def _get_font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()


def overlay_contour(pil_img, mask_512, color=(255, 0, 255), width=3):
    """
    mask_512: HxW, values in {0,1} or {0,255}
    Draw contour only, no fill.
    """
    m = Image.fromarray((mask_512 > 0).astype(np.uint8) * 255).convert("L")
    dil = m.filter(ImageFilter.MaxFilter(size=2 * width + 1))
    ero = m.filter(ImageFilter.MinFilter(size=2 * width + 1))
    edge = Image.fromarray(
        np.clip(np.array(dil, np.int16) - np.array(ero, np.int16), 0, 255).astype(np.uint8)
    )

    img = pil_img.convert("RGB")
    edge_np = np.array(edge)
    img_np = np.array(img)
    img_np[edge_np > 0] = np.array(color, dtype=np.uint8)
    return Image.fromarray(img_np)


def make_row(images, titles=None, subtitles=None, pad=10, title_h=42, sub_h=24, bg=(255, 255, 255)):
    """Create a horizontal row with one title and one subtitle per image."""
    if not images:
        raise ValueError("images must be non-empty")

    w, h = images[0].size
    n = len(images)
    top_h = title_h + (sub_h if subtitles else 0)
    canvas = Image.new("RGB", (n * w + (n + 1) * pad, h + top_h + 2 * pad), bg)
    draw = ImageDraw.Draw(canvas)
    title_font = _get_font(20)
    sub_font = _get_font(15)

    for i, im in enumerate(images):
        x = pad + i * (w + pad)
        y = pad + top_h
        canvas.paste(im, (x, y))

        if titles:
            draw.text((x, pad), titles[i], fill=(0, 0, 0), font=title_font)
        if subtitles:
            draw.text((x, pad + title_h), subtitles[i], fill=(60, 60, 60), font=sub_font)

    return canvas


def stack_rows(rows, headers=None, pad=12, header_h=30, bg=(255, 255, 255)):
    """Stack multiple row images vertically with optional row headers."""
    if not rows:
        raise ValueError("rows must be non-empty")

    widths = [im.size[0] for im in rows]
    heights = [im.size[1] for im in rows]
    total_h = pad
    for i, h in enumerate(heights):
        total_h += h + pad
        if headers:
            total_h += header_h

    canvas = Image.new("RGB", (max(widths) + 2 * pad, total_h), bg)
    draw = ImageDraw.Draw(canvas)
    header_font = _get_font(22)

    cur_y = pad
    for i, row_im in enumerate(rows):
        if headers:
            draw.text((pad, cur_y), headers[i], fill=(0, 0, 0), font=header_font)
            cur_y += header_h
        canvas.paste(row_im, (pad, cur_y))
        cur_y += row_im.size[1] + pad

    return canvas
