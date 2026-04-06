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
import tempfile
import os
from google import genai
from google.genai import types
from PIL import Image

from utils import (
    on_queue_update,
    downsize_image,
    expand_bbox,
    xywh_to_cxcywh,
    scale_bbox,
    crop_region_pil,
    paste_region_pil,
)

load_dotenv()

MAX_DIMENSION = 800  # Working resolution for Florence
BBOX_EXPANSION_FACTOR = 1.0  # How much to expand the bbox


def tv_inpaint(input_image_path, reference_image_path, output_image_path, verbose=False):
    """
    Replace a TV screen in an image with a reference image.
    
    Args:
        input_image_path: Path to the image containing a TV screen
        reference_image_path: Path to the image to display on the TV
        output_image_path: Path to save the final result
        verbose: If True, print progress information
    """
    def log(msg):
        if verbose:
            print(msg)
    
    # ============ Step 1: Load images and downsize for Florence ============
    log("=" * 50)
    log("Step 1: Loading images and downsizing for Florence...")

    # Load original image as PIL
    original_img = Image.open(input_image_path)
    orig_width, orig_height = original_img.size
    log(f"Original image size: {orig_width}x{orig_height}")

    # Downsize and save to temp file for fal upload
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
        downsized_path = tmp.name
    
    try:
        _, scale_factor = downsize_image(input_image_path, downsized_path, MAX_DIMENSION)
        upsizing_factor = 1 / scale_factor
        log(f"Scale factor: {scale_factor:.4f}, will upscale by {upsizing_factor:.4f}x at the end")

        downsized_url = fal_client.upload_file(downsized_path)
        log(f"Uploaded downsized image: {downsized_url}")
    finally:
        # Clean up temp file after upload
        if os.path.exists(downsized_path):
            os.remove(downsized_path)

    # Load reference image as PIL
    reference_img = Image.open(reference_image_path)
    log(f"Loaded reference image: {reference_img.size}")

    # ============ Step 2: Run Florence 2 for TV detection ============
    log("=" * 50)
    log("Step 2: Running Florence 2 open-vocab detection...")
    start_time = time.time()

    florence_result = fal_client.subscribe(
        "fal-ai/florence-2-large/open-vocabulary-detection",
        arguments={
            "image_url": downsized_url,
            "text_input": "Television screens"
        },
        with_logs=verbose,
        on_queue_update=on_queue_update if verbose else lambda x: None,
    )

    log(f"Florence took {time.time() - start_time:.2f}s")
    log(f"Florence result: {florence_result}")

    # Get bboxes (Florence returns corner x,y,w,h)
    bboxes = florence_result['results']['bboxes']
    tvs_found = len(bboxes)
    
    if tvs_found == 0:
        log("No TV screens found in the image")
        return None
    
    log(f"Found {tvs_found} TV screen(s)")

    # Initialize Gemini client once
    client = genai.Client()
    
    # Working image that accumulates all edits
    working_img = original_img.copy()

    # ============ Step 3-5: Process each TV ============
    for i, bbox_xywh in enumerate(bboxes):
        log("=" * 50)
        log(f"Processing TV {i + 1}/{tvs_found}...")
        
        # Convert to center coords
        log(f"TV bbox (corner coords from Florence): {bbox_xywh}")
        bbox = xywh_to_cxcywh(bbox_xywh)
        log(f"TV bbox (center coords): {bbox}")

        # Scale up bbox to original image coordinates
        bbox_original = scale_bbox(bbox, upsizing_factor)
        log(f"TV bbox (original scale): {bbox_original}")

        # Expand bbox on the original image
        expanded_cx, expanded_cy, expanded_w, expanded_h = expand_bbox(
            bbox_original, BBOX_EXPANSION_FACTOR, orig_width, orig_height
        )
        log(f"Expanded region: cx={expanded_cx}, cy={expanded_cy}, w={expanded_w}, h={expanded_h}")

        # Crop from the WORKING image (includes previous edits)
        region_img = crop_region_pil(working_img, expanded_cx, expanded_cy, expanded_w, expanded_h, verbose=verbose)

        # Run Gemini Nano Banana
        log(f"Running Gemini Nano Banana for TV {i + 1}...")
        start_time = time.time()

        response = client.models.generate_content(
            model="gemini-3.1-flash-image-preview",
            contents=[
                "Edit this image so the TV screen displays the content from the reference image. Do NOT edit anything on the TV frame or the surroundig area.",
                region_img,
                "Reference image to display on the TV screen:",
                reference_img,
            ],
            config=types.GenerateContentConfig(
                response_modalities=["TEXT", "IMAGE"],
            ),
        )

        log(f"Nano Banana took {time.time() - start_time:.2f}s")

        # Extract the generated image
        inpaint_result_img = None
        try:
            if response.candidates and response.candidates[0].content and response.candidates[0].content.parts:
                for part in response.candidates[0].content.parts:
                    if part.inline_data is not None:
                        inpaint_result_img = Image.open(io.BytesIO(part.inline_data.data))
                        log(f"Inpaint result size: {inpaint_result_img.size}")
                        break
        except (IndexError, AttributeError) as e:
            log(f"Error extracting image from Gemini response: {e}")

        if inpaint_result_img is None:
            log(f"Warning: Gemini did not return an image for TV {i + 1}, skipping...")
            continue

        # Paste edited region back into working image
        working_img = paste_region_pil(working_img, inpaint_result_img, expanded_cx, expanded_cy, expanded_w, expanded_h, verbose=verbose)
        log(f"TV {i + 1}/{tvs_found} complete")

    # Save final result
    log("=" * 50)
    log("Saving final result...")
    working_img.save(output_image_path)
    log(f"Final result saved to: {output_image_path}")

    log("=" * 50)
    log("Pipeline complete!")
    
    return output_image_path


if __name__ == "__main__":
    # Example usage
    image_name = "multiple_1_src"
    tv_inpaint(
        input_image_path=f"./example_images/{image_name}.jpg",
        reference_image_path="./example_input_images/beach-1.jpg",
        output_image_path=f"./example_output/{image_name}_output.jpg",
        verbose=True
    )
