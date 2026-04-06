"""
TV Inpaint Pipeline
1. Downsize image for processing
2. Run Florence 2 open-vocab detection to find TV screen bbox
3. Expand bbox into square, crop that region from downsized image
4. Run Gemini Nano Banana to edit the TV screen
5. Paste edited region back into the ORIGINAL full-scale image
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
)

load_dotenv()

# ============ Configuration ============
input_image_path = "./example_images/9_src.jpg"
reference_image_path = "./example_input_images/beach-1.jpg"

# Processing paths
reference_image_downsized_path = "./example_processing/reference_image_downsized.jpg"
downsized_image_path = "./example_processing/pipeline_downsized.jpg"
region_image_path = "./example_processing/pipeline_region.jpg"
inpaint_result_path = "./example_processing/pipeline_inpaint_result.png"
output_image_path = "./example_output/pipeline_result.jpg"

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


# ============ Step 3: Expand bbox 2x and crop region from downsized image ============
print("=" * 50)
print("Step 3: Expanding bbox and cropping region from downsized image...")
img_width, img_height = get_image_dimensions(downsized_image_path)
expanded_cx, expanded_cy, expanded_w, expanded_h = expand_bbox(
    bbox, bbox_expansion_factor, img_width, img_height
)
print(f"Expanded region: cx={expanded_cx}, cy={expanded_cy}, w={expanded_w}, h={expanded_h}")

crop_region(downsized_image_path, expanded_cx, expanded_cy, expanded_w, expanded_h, region_image_path)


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


# ============ Step 5: Paste edited region back into ORIGINAL full-scale image ============
print("=" * 50)
print("Step 5: Pasting edited region back into original image...")

# Scale up the bbox coordinates to original image size
original_cx = expanded_cx * upsizing_factor
original_cy = expanded_cy * upsizing_factor
original_w = expanded_w * upsizing_factor
original_h = expanded_h * upsizing_factor
print(f"Original scale region: cx={original_cx:.1f}, cy={original_cy:.1f}, w={original_w:.1f}, h={original_h:.1f}")

paste_region(input_image_path, inpaint_result_path, original_cx, original_cy, original_w, original_h, output_image_path)
print(f"Final result saved to: {output_image_path}")

print("=" * 50)
print("Pipeline complete!")
