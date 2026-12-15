from io import BytesIO

from PIL import Image, ImageDraw, ImageFont


ORANGE = (255, 165, 30)
BLUE = (89, 177, 255)


def annotate_jpeg(jpeg, items):
    if not items:
        return jpeg

    with Image.open(BytesIO(jpeg)) as original:
        photo = original.convert('RGB')
    draw = ImageDraw.Draw(photo)
    font = ImageFont.load_default(size=14)
    radius = 5
    gap = radius + 4
    padding = 4
    centers = [(item.x, item.y) for item in items]
    occupied = [(x - radius, y - radius, x + radius, y + radius) for x, y in centers]

    for item in items:
        details = (f'Height {item.grasp_height_mm:g} mm  Angle {item.grasp_angle_deg:g}°  '
                   f'Pitch {item.grasp_pitch_deg:g}°')
        status = 'Recyclable' if item.recyclable else 'Non-recyclable'
        name = ' '.join(item.label.split())
        lines = ((name, ORANGE), (details, ORANGE), (status, BLUE))
        bounds = [draw.textbbox((0, 0), line, font=font) for line, _ in lines]
        line_height = max(box[3] for box in bounds) + 2
        width = max(box[2] for box in bounds) + 2 * padding
        height = len(lines) * line_height + 2 * padding
        x, y = item.x, item.y
        positions = (
            (x + gap, y - height // 2),
            (x - gap - width, y - height // 2),
            (x - width // 2, y - gap - height),
            (x - width // 2, y + gap),
        )
        for left, top in positions:
            left = max(0, min(left, photo.width - width))
            top = max(0, min(top, photo.height - height))
            right, bottom = left + width - 1, top + height - 1
            if not any(left <= r and right >= l and top <= b and bottom >= t
                       for l, t, r, b in occupied):
                break

        occupied.append((left, top, right, bottom))
        anchor = (min(right, max(left, x)), min(bottom, max(top, y)))
        draw.line(((x, y), anchor), fill=ORANGE, width=2)
        draw.rectangle((left, top, right, bottom), fill=(20, 23, 28))
        text_x, text_y = left + padding, top + padding
        for line, color in lines:
            draw.text((text_x, text_y), line, font=font, fill=color)
            text_y += line_height

    for x, y in centers:
        draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                     fill=ORANGE, outline=(20, 23, 28))

    output = BytesIO()
    photo.save(output, format='JPEG', quality=95, subsampling=0)
    return output.getvalue()
