"""
TV Inpaint Pipeline
1. Downsize image for Florence detection
2. Run Florence 2 open-vocab detection to find TV screen bbox
3. Scale up bbox to original size, crop full-res region from original image
4. Run Gemini Nano Banana to edit the TV screen
5. Paste edited region back into the original full-scale image
"""

from dotenv import load_dotenv
import fal_client
import time
import io
from google import genai
from google.genai import types
from PIL import Image

from utils import (
    on_queue_update,
    downsize_image,
    expand_bbox,
    crop_region,
    get_image_dimensions,
    xywh_to_cxcywh,
    paste_region,
    scale_bbox,
)

load_dotenv()

# ============ Configuration ============
image_name = "99_src"
input_image_path = f"./example_images/{image_name}.jpg"
reference_image_path = "./example_input_images/beach-1.jpg"

# Processing paths
reference_image_downsized_path = "./example_processing/beach-1_downsized.jpg"
downsized_image_path = f"./example_processing/{image_name}_downsized.jpg"
region_image_path = f"./example_processing/{image_name}_region.jpg"
inpaint_result_path = f"./example_processing/{image_name}_inpaint_result.png"
output_image_path = f"./example_output/{image_name}_output.jpg"

max_dimension = 800  # Working resolution for the pipeline
bbox_expansion_factor = 1.0  # How much to expand the bbox


# ============ Step 1: Downsize images for processing ============
print("=" * 50)
print("Step 1: Downsizing images for processing...")
_, scale_factor = downsize_image(input_image_path, downsized_image_path, max_dimension)
upsizing_factor = 1 / scale_factor
print(f"Scale factor: {scale_factor:.4f}, will upscale by {upsizing_factor:.4f}x at the end")

downsized_url = fal_client.upload_file(downsized_image_path)
print(f"Uploaded downsized image: {downsized_url}")

downsize_image(reference_image_path, reference_image_downsized_path, max_dimension)
print(f"Downsized reference image saved to: {reference_image_downsized_path}")


# ============ Step 2: Run Florence 2 for TV detection ============
print("=" * 50)
print("Step 2: Running Florence 2 open-vocab detection...")
start_time = time.time()

florence_result = fal_client.subscribe(
    "fal-ai/florence-2-large/open-vocabulary-detection",
    arguments={
        "image_url": downsized_url,
        "text_input": "Television screens"
    },
    with_logs=True,
    on_queue_update=on_queue_update,
)

print(f"Florence took {time.time() - start_time:.2f}s")
print(f"Florence result: {florence_result}")

# Get bbox (Florence returns corner x,y,w,h) and convert to center coords
bbox_xywh = florence_result['results']['bboxes'][0]
print(f"TV bbox (corner coords from Florence): {bbox_xywh}")
bbox = xywh_to_cxcywh(bbox_xywh)
print(f"TV bbox (center coords): {bbox}")


# ============ Step 3: Scale up bbox and crop full-res region from original image ============
print("=" * 50)
print("Step 3: Scaling up bbox and cropping full-res region from original image...")

# Scale up bbox to original image coordinates
bbox_original = scale_bbox(bbox, upsizing_factor)
print(f"TV bbox (original scale): {bbox_original}")

# Expand bbox on the original image
orig_width, orig_height = get_image_dimensions(input_image_path)
expanded_cx, expanded_cy, expanded_w, expanded_h = expand_bbox(
    bbox_original, bbox_expansion_factor, orig_width, orig_height
)
print(f"Expanded region (original scale): cx={expanded_cx}, cy={expanded_cy}, w={expanded_w}, h={expanded_h}")

# Crop from the ORIGINAL full-res image
crop_region(input_image_path, expanded_cx, expanded_cy, expanded_w, expanded_h, region_image_path)


# ============ Step 4: Nano Banana (Gemini image editing) ============
print("=" * 50)
print("Step 4: Running Gemini Nano Banana...")

client = genai.Client()

# Load the region and reference images
region_img = Image.open(region_image_path)
reference_img = Image.open(reference_image_downsized_path)

start_time = time.time()

response = client.models.generate_content(
    model="gemini-3.1-flash-image-preview",
    contents=[
        "Edit this image so the TV screen displays the content from the reference image. Keep the TV frame and surrounding area intact.",
        region_img,
        "Reference image to display on the TV screen:",
        reference_img,
    ],
    config=types.GenerateContentConfig(
        response_modalities=["TEXT", "IMAGE"],
    ),
)

print(f"Nano Banana took {time.time() - start_time:.2f}s")

# Save the generated image
for part in response.candidates[0].content.parts:
    if part.inline_data is not None:
        result_img = Image.open(io.BytesIO(part.inline_data.data))
        result_img.save(inpaint_result_path)
        print(f"Saved inpaint result to: {inpaint_result_path}")
        print(f"Inpaint result size: {result_img.size}")
        break


# ============ Step 5: Paste edited region back into original full-scale image ============
print("=" * 50)
print("Step 5: Pasting edited region back into original image...")

# expanded_cx/cy/w/h are already in original scale from Step 3
paste_region(input_image_path, inpaint_result_path, expanded_cx, expanded_cy, expanded_w, expanded_h, output_image_path)
print(f"Final result saved to: {output_image_path}")

print("=" * 50)
print("Pipeline complete!")
