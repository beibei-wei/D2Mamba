import os
from PIL import Image, ImageDraw, ImageFont


# ===================== Configuration =====================
method_dirs = [ ("ours_D2Mamba", "results/seg/seg_results/color_predictions")]  
save_dir = "./"
roi_list = [
    #["00327D", 122,8,220,63, 2],          #MSRS
    #["00730N", 218,153,276,204,2],        #MSRS
    #["01403D",  497,48,534,75,5],         #MFNet
    #["01312N",   553,209,625,260,3],      #MFNet // left_bottom
    #["220094",   965,447,1075,504,5],     #LLVIP // left_bottom
    #["00196D",   564,215,613,243,4],      #Seg_result
    #["00516D",     289,228,334,257,3],    #Seg_result
    ["01405D",     [84,226,121,285,3],[312,242,460,278,2]],     #Seg_result

]
margin = 20
column_gap = 20
# right_bottom, right_top, left_bottom, or left_top
zoom_corner = "right_bottom"
zoom_gap = 10  # Horizontal spacing between insets; first ROI is at zoom_corner.
roi_colors = ("red", "lime", "cyan", "yellow", "magenta")
font_size = 24
# Set a font path here if needed (especially for non-English method names).
font_path = None
# =========================================================

IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".bmp", ".tiff"]


def find_image_path(root_dir, filename):
    for ext in IMAGE_EXTENSIONS:
        image_path = os.path.join(root_dir, filename + ext)
        if os.path.isfile(image_path):
            return image_path
    return None


def is_valid_roi(x1, y1, x2, y2, width, height):
    return 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height


def load_font():
    if font_path:
        return ImageFont.truetype(font_path, font_size)
    for candidate in ("msyh.ttc", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, font_size)
        except OSError:
            pass
    return ImageFont.load_default()


def build_comparison(images, roi, scale=None, corner=None):
    """Return a canvas of labeled originals with enlarged ROI corner insets.

    images is a sequence of (method name, PIL image). Source images are not
    modified or resized. Equal source dimensions ensure comparable ROI pixels.
    """
    if not images:
        raise ValueError("No method images supplied")
    # Preserve the existing (images, roi, scale) calling convention.
    regions = [(*roi, scale)] if scale is not None else roi
    if not regions:
        raise ValueError("At least one ROI is required")
    width, height = images[0][1].size
    if any(img.size != (width, height) for _, img in images):
        raise ValueError("Method images must have the same dimensions")
    corner = zoom_corner if corner is None else corner
    if corner not in ("right_bottom", "right_top", "left_bottom", "left_top"):
        raise ValueError(f"Invalid zoom corner: {corner}")
    insets = []
    offset = 0
    for region_index, region in enumerate(regions):
        if not isinstance(region, (list, tuple)) or len(region) != 5:
            raise ValueError("Each ROI must contain x1, y1, x2, y2, scale")
        x1, y1, x2, y2, factor = region
        if any(type(value) is not int for value in region[:4]):
            raise ValueError("ROI coordinates must be integers")
        if type(factor) is not int or factor <= 0:
            raise ValueError("Scale must be a positive integer")
        if not is_valid_roi(x1, y1, x2, y2, width, height):
            raise ValueError(f"ROI {region[:4]} is outside image size {(width, height)}")
        zw, zh = (x2 - x1) * factor, (y2 - y1) * factor
        if offset + zw > width or zh > height:
            raise ValueError("Combined zoom insets exceed image size; reduce scales or ROI sizes")
        position = (width - offset - zw if corner.startswith("right") else offset,
                    height - zh if corner.endswith("bottom") else 0)
        insets.append(((x1, y1, x2, y2), (zw, zh), position,
                       roi_colors[region_index % len(roi_colors)]))
        offset += zw + zoom_gap
    font = load_font()
    labels = [str(name) for name, _ in images]
    boxes = [font.getbbox(label) for label in labels]
    label_height = max(box[3] - box[1] for box in boxes) + 16
    column_width = max(width, max(b[2] - b[0] for b in boxes))
    canvas_width = margin * 2 + len(images) * column_width + (len(images) - 1) * column_gap
    canvas_height = margin * 2 + label_height + height
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    draw = ImageDraw.Draw(canvas)
    original_y = margin + label_height

    for index, ((_, source), label, box) in enumerate(zip(images, labels, boxes)):
        column_x = margin + index * (column_width + column_gap)
        original = source.convert("RGB")
        # Always crop the untouched source, never a previously pasted inset.
        for bounds, size, position, color in insets:
            zoom = source.convert("RGB").crop(bounds).resize(size, Image.Resampling.BICUBIC)
            ImageDraw.Draw(zoom).rectangle(
                (0, 0, size[0] - 1, size[1] - 1), outline=color, width=3
            )
            original.paste(zoom, position)
        for (x1, y1, x2, y2), _, _, color in insets:
            ImageDraw.Draw(original).rectangle(
                (x1, y1, x2 - 1, y2 - 1), outline=color, width=3
            )
        draw.text(
            (column_x + (column_width - (box[2] - box[0])) // 2 - box[0], margin - box[1]),
            label, font=font, fill="black",
        )
        canvas.paste(original, (column_x + (column_width - width) // 2, original_y))
    return canvas


def process_image(methods, roi_config, output_dir):
    if len(roi_config) < 2:
        print(f"Skip invalid ROI config: {roi_config}")
        return False
    filename = roi_config[0]
    regions = roi_config[1:]
    if not isinstance(regions[0], (list, tuple)):
        regions = [regions]  # Legacy flat configuration.
    images = []
    try:
        for name, folder in methods:
            image_path = find_image_path(folder, filename)
            if image_path is None:
                # Skip the entire comparison to avoid silently omitting a method.
                print(f"Skip {filename}: image not found for {name} in {folder}")
                return False
            with Image.open(image_path) as source:
                images.append((name, source.convert("RGB")))
        canvas = build_comparison(images, regions)
    except (OSError, ValueError) as exc:
        print(f"Skip {filename}: {exc}")
        return False

    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"{filename}_comparison.png")
    canvas.save(save_path, dpi=(300, 300))
    print("Saved to:", save_path)
    return True


def main():
    success_count = sum(process_image(method_dirs, config, save_dir) for config in roi_list)
    print(f"Saved {success_count}/{len(roi_list)} comparison images.")


if __name__ == "__main__":
    main()
