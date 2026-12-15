import os
import math
import numpy as np
from PIL import Image, ImageDraw
# =========================
# 1. Path settings
# =========================
content_image_path = "../Figs/content/c.jpg"
style_image_path = "../Figs/style/s.jpg"
attention_path = "./results/Attention_map/PFT_light_attention_map_w32_L9.npy"

# =========================
# 2. Basic parameters
# =========================
batch_index = 0
num_heads_index = 0
query_index = 110           # query token index in content image
patch_size = 16            # token patch size, must match your model, important
visual_scale = 0.01        # for visualization
alpha_strength = 0.75      # overlay transparency strength

# =========================
# 3. Load images
# =========================
content_image = Image.open(content_image_path).convert("RGBA")
style_image = Image.open(style_image_path).convert("RGBA")

content_w, content_h = content_image.size
style_w, style_h = style_image.size

# =========================
# 4. Infer token grid size
# =========================
assert content_h % patch_size == 0 and content_w % patch_size == 0, \
    f"Content image size ({content_w}, {content_h}) must be divisible by patch_size={patch_size}"

assert style_h % patch_size == 0 and style_w % patch_size == 0, \
    f"Style image size ({style_w}, {style_h}) must be divisible by patch_size={patch_size}"

content_token_h = content_h // patch_size
content_token_w = content_w // patch_size
style_token_h = style_h // patch_size
style_token_w = style_w // patch_size

n = content_token_h * content_token_w
m = style_token_h * style_token_w

# =========================
# 5. Load attention map
# =========================
attn = np.load(attention_path)
print(attn.shape)

# Expected shape: (b, head, n, m)
assert attn.ndim == 4, f"Expected 4D attention map, but got shape {attn.shape}"
B, H, N, M = attn.shape

assert batch_index < B, f"batch_index={batch_index} out of range, B={B}"
assert num_heads_index < H, f"num_heads_index={num_heads_index} out of range, H={H}"
assert query_index < N, f"query_index={query_index} out of range, N={N}"

assert N == n, \
    f"Attention n={N} does not match content token number {n} " \
    f"({content_token_h}x{content_token_w})"

assert M == m, \
    f"Attention m={M} does not match style token number {m} " \
    f"({style_token_h}x{style_token_w})"

# =========================
# 6. Extract cross-attention vector
# =========================
# shape: (m,)
attention_vector = attn[batch_index, num_heads_index, query_index]

# reshape to style token map
attention_map = attention_vector.reshape(style_token_h, style_token_w)

# =========================
# 7. Normalize for visualization
# =========================
# Method 1: visual_scale-based clipping
# scaled_attention_map = np.clip(attention_map / visual_scale, 0, 1)

# If you prefer adaptive normalization, replace the above with:
# eps = 1e-8
# scaled_attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min() + eps)


scaled_attention_map = np.clip(attention_map / visual_scale, 0, 1)
gamma = 0.5   # 推荐 0.4 ~ 0.7
scaled_attention_map = np.power(scaled_attention_map, gamma)



# =========================
# 8. Build overlay on style image
# =========================
overlay = Image.new("RGBA", style_image.size, (255, 0, 0, 0))

for i in range(style_token_h):
    for j in range(style_token_w):
        alpha = int(scaled_attention_map[i, j] * 255 * alpha_strength)

        # fill the whole patch region
        x0 = j * patch_size
        y0 = i * patch_size
        x1 = x0 + patch_size
        y1 = y0 + patch_size

        for y in range(y0, y1):
            for x in range(x0, x1):
                overlay.putpixel((x, y), (255, 0, 0, alpha))

# Blend attention overlay with style image
blended_style_image = Image.alpha_composite(style_image, overlay)

# =========================
# 9. Mark query position on content image
# =========================
query_x_token = query_index % content_token_w
query_y_token = query_index // content_token_w

x0 = query_x_token * patch_size
y0 = query_y_token * patch_size
x1 = x0 + patch_size - 1
y1 = y0 + patch_size - 1

content_with_query = content_image.copy()
draw = ImageDraw.Draw(content_with_query)
draw.rectangle((x0, y0, x1, y1), outline="red", width=max(1, patch_size // 4))

# optional: draw a center dot
cx = x0 + patch_size // 2
cy = y0 + patch_size // 2
draw.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), fill="yellow")

# =========================
# 10. Save results
# =========================
os.makedirs("./visualization_results", exist_ok=True)

style_overlay_save_path = (
    f"./visualization_results/style_attention_overlay_b{batch_index}_h{num_heads_index}_q{query_index}.png"
)
content_query_save_path = (
    f"./visualization_results/content_query_location_b{batch_index}_h{num_heads_index}_q{query_index}.png"
)

blended_style_image.save(style_overlay_save_path)
content_with_query.save(content_query_save_path)

print(f"Style attention overlay saved to {style_overlay_save_path}")
print(f"Content image with query location saved to {content_query_save_path}")
print(f"Content token grid: {content_token_h} x {content_token_w} = {n}")
print(f"Style token grid: {style_token_h} x {style_token_w} = {m}")
print(f"Selected query token position in content image: ({query_x_token}, {query_y_token})")