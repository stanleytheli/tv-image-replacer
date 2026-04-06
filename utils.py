import os
import requests
import fal_client
from PIL import Image


def clip(x, a, b):
    """Clip value x to be within [a, b]."""
    return max(a, min(x, b))


def download_image(url, filename):
    """Download an image from a URL and save it locally."""
    response = requests.get(url)
    if response.status_code == 200:
        with open(filename, 'wb') as f:
            f.write(response.content)
        print(f"Saved: {filename}")
    else:
        print(f"Failed to download. Status code: {response.status_code}")


def on_queue_update(update):
    """Callback for fal_client queue updates."""
    if isinstance(update, fal_client.InProgress):
        for log in update.logs:
            print(log["message"])


def get_downsizing_factor(image_path, max_dim):
    """Calculate the factor to downsize image so largest dimension is max_dim."""
    img = Image.open(image_path)
    width, height = img.size
    factor = max_dim / max(width, height)
    return min(factor, 1.0) # If factor > 1.0, the image is already smaller than max_dim, so don't do anything.


def downsize_image(image_path, downsized_path, max_dim):
    """
    Downsize image so largest dimension is at most max_dim.
    Returns: (downsized_path, scale_factor)
    """
    scale_factor = get_downsizing_factor(image_path, max_dim)
    img = Image.open(image_path)
    img = img.resize((int(img.width * scale_factor), int(img.height * scale_factor)), Image.LANCZOS)
    img.save(downsized_path)
    return downsized_path, scale_factor


def scale_bbox(bbox, scale_factor):
    """
    Scale a bbox (cx, cy, w, h dict) by a factor.
    Returns a new bbox dict with scaled coordinates.
    """
    return {
        'x': bbox['x'] * scale_factor,
        'y': bbox['y'] * scale_factor,
        'w': bbox['w'] * scale_factor,
        'h': bbox['h'] * scale_factor,
        'label': bbox.get('label', '')
    }


def xywh_to_cxcywh(bbox):
    """
    Convert bbox from corner (x, y, w, h) to center (cx, cy, w, h).
    Florence returns corner coordinates, our functions expect center coordinates.
    """
    x = bbox['x']
    y = bbox['y']
    w = bbox['w']
    h = bbox['h']
    return {
        'x': x + w / 2,
        'y': y + h / 2,
        'w': w,
        'h': h,
        'label': bbox.get('label', '')
    }


def expand_bbox(bbox, expansion_factor, img_width, img_height):
    """
    Expand a bbox (cx, cy, w, h) into a SQUARE by expansion_factor, clipped to image bounds.
    Takes the larger dimension, multiplies by expansion_factor for the square side length.
    Returns (cx, cy, side, side) as integers - center coords format.
    """
    cx = bbox['x']
    cy = bbox['y']
    w = bbox['w']
    h = bbox['h']
    
    # Take larger dimension and expand to get square side length
    side = max(w, h) * expansion_factor
    
    # Calculate corners and clip to image bounds
    x1 = clip(int(cx - side / 2), 0, img_width)
    y1 = clip(int(cy - side / 2), 0, img_height)
    x2 = clip(int(cx + side / 2), 0, img_width)
    y2 = clip(int(cy + side / 2), 0, img_height)
    
    # Convert back to center coords
    clipped_w = x2 - x1
    clipped_h = y2 - y1
    clipped_cx = x1 + clipped_w / 2
    clipped_cy = y1 + clipped_h / 2
    
    return int(clipped_cx), int(clipped_cy), clipped_w, clipped_h


def crop_region(image_path, cx, cy, w, h, output_path):
    """
    Crop a region from an image using center coords (cx, cy, w, h).
    Returns the output path.
    """
    img = Image.open(image_path)
    x1 = int(cx - w / 2)
    y1 = int(cy - h / 2)
    x2 = int(cx + w / 2)
    y2 = int(cy + h / 2)
    cropped = img.crop((x1, y1, x2, y2))
    cropped.save(output_path)
    print(f"Cropped region ({w}x{h}) saved to: {output_path}")
    return output_path


def get_image_dimensions(image_path):
    """Get (width, height) of an image."""
    img = Image.open(image_path)
    return img.size


def bbox_to_region_coords(original_bbox, region_bbox):
    """
    Convert a bbox from original image coordinates to cropped region coordinates.
    Both use center coords (cx, cy, w, h).
    region_bbox is the (cx, cy, w, h) tuple of the cropped region.
    Returns a new bbox dict in the region's coordinate system.
    """
    region_cx, region_cy, region_w, region_h = region_bbox
    # Region's top-left corner in original image coords
    region_x1 = region_cx - region_w / 2
    region_y1 = region_cy - region_h / 2
    # Bbox center relative to region's top-left
    return {
        'x': original_bbox['x'] - region_x1,
        'y': original_bbox['y'] - region_y1,
        'w': original_bbox['w'],
        'h': original_bbox['h'],
        'label': original_bbox.get('label', '')
    }


def upscale_image(image_path, output_path, scale_factor):
    """
    Upscale an image by scale_factor.
    Returns the output path.
    """
    img = Image.open(image_path)
    new_width = int(img.width * scale_factor)
    new_height = int(img.height * scale_factor)
    img_upscaled = img.resize((new_width, new_height), Image.LANCZOS)
    img_upscaled.save(output_path)
    print(f"Upscaled from {img.width}x{img.height} to {new_width}x{new_height}")
    return output_path


def convert_to_binary_mask(mask_path, output_path):
    """
    Convert SAM's RGBA mask output to a binary mask.
    White (255) = area to inpaint, Black (0) = keep.
    """
    img = Image.open(mask_path).convert('RGBA')
    # Create binary mask: white where alpha > 0, black elsewhere
    alpha = img.split()[3]  # Get alpha channel
    binary_mask = alpha.point(lambda x: 255 if x > 0 else 0)
    binary_mask.convert('L').save(output_path)
    print(f"Converted to binary mask: {output_path}")
    return output_path


def create_white_mask(image_path, output_path):
    """
    Create an all-white mask matching the dimensions of the given image.
    """
    img = Image.open(image_path)
    white_mask = Image.new('L', (img.width, img.height), 255)
    white_mask.save(output_path)
    print(f"Created white mask ({img.width}x{img.height}): {output_path}")
    return output_path


def paste_region(base_image_path, region_image_path, cx, cy, w, h, output_path):
    """
    Paste a region back into the base image at the specified location.
    The region is resized to (w, h) before pasting.
    Location is specified in center coords (cx, cy, w, h).
    """
    base_img = Image.open(base_image_path)
    region_img = Image.open(region_image_path)
    
    # Resize region to match the expected dimensions
    region_resized = region_img.resize((int(w), int(h)), Image.LANCZOS)
    
    # Calculate top-left corner for pasting
    x1 = int(cx - w / 2)
    y1 = int(cy - h / 2)
    
    # Paste the region onto the base image
    base_img.paste(region_resized, (x1, y1))
    base_img.save(output_path)
    print(f"Pasted region at ({x1}, {y1}) with size ({int(w)}x{int(h)})")
    return output_path


# ============ In-memory versions (no file I/O) ============

def crop_region_pil(img, cx, cy, w, h, verbose=False):
    """
    Crop a region from a PIL Image using center coords (cx, cy, w, h).
    Returns the cropped PIL Image.
    """
    x1 = int(cx - w / 2)
    y1 = int(cy - h / 2)
    x2 = int(cx + w / 2)
    y2 = int(cy + h / 2)
    cropped = img.crop((x1, y1, x2, y2))
    if verbose:
        print(f"Cropped region ({int(w)}x{int(h)})")
    return cropped


def paste_region_pil(base_img, region_img, cx, cy, w, h, verbose=False):
    """
    Paste a region onto a PIL Image at the specified location.
    The region is resized to (w, h) before pasting.
    Returns a new PIL Image with the region pasted.
    """
    # Make a copy so we don't modify the original
    result = base_img.copy()
    
    # Resize region to match the expected dimensions
    region_resized = region_img.resize((int(w), int(h)), Image.LANCZOS)
    
    # Calculate top-left corner for pasting
    x1 = int(cx - w / 2)
    y1 = int(cy - h / 2)
    
    # Paste the region onto the base image
    result.paste(region_resized, (x1, y1))
    if verbose:
        print(f"Pasted region at ({x1}, {y1}) with size ({int(w)}x{int(h)})")
    return result
