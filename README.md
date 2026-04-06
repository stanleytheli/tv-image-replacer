# TV Screen Replacer

A pipeline that  detects TV screens in images and replaces their content with a reference image.

![](before_after.jpg)

## Usage

```bash
python run.py --input_dir ./input_images --output_dir ./output_images --reference ./beach.jpg
```
`input_dir`: The directory of real estate photos.

`output_dir`: The output directory.

`reference`: The path to the image to put onto the TVs.


## How It Works

The pipeline follows four main steps:

1. **Downsize for Detection** — The input image is downsized (max 800px) for efficient object detection. The scale factor is preserved to map coordinates back to the original resolution.

2. **TV Detection** — The downsized image is sent to `florence-2-large/open-vocabulary-detection`. Florence returns bounding boxes for all detected TVs.

3. **Bounding Box Cropping** — We use those bounding boxes to isolate the TVs in the image.

4. **Gemini Nano Banana Editing** — We feed these cropped TVs into `gemini-3.1-flash-image-preview`, which is told to edit the reference image in. We paste the result back into the original image.

For images with multiple TVs, steps 3-4 repeat for each detection.


**Arguments:**
- `--input_dir` — Directory containing images with TV screens
- `--output_dir` — Directory for output images (created if needed)
- `--reference` — Image to display on TV screens
- `--verbose` — Show detailed progress (optional)

Output files are named `{original}_edited.{ext}`.

## Examples

![](example_images/9_src.jpg)
![](example_output/9_src_edited.jpg)
![](example_images/398_src.jpg)
![](example_output/398_src_edited.jpg)

![](example_images/multiple_1_src.jpg)
![](example_output/multiple_1_src_edited.jpg)

## Design Decisions

### Why Not Simple Algorithms?

Instead of using Florence 2 and Nano Banana, which are both decently heavy models, we could've used SAM 3.1 (relatively light) to segment the TV out and used simple corner detection algorithms.

This approach would probably work for most cases, but I abandoned it due to edge cases including lighting and obstructions. 

### Why Florence 2 Over SAM?

Initially I tried SAM 3.1 to segment the TV out of the image. This proved unreliable; it would fail to detect TVs in certain images. Presumably, SAM 3.1's primary purpose is segmentation, so it's not as good at just finding stuff. 

Florence 2 open vocabulary detection doesn't perform segmentation, and only returns bounding boxes. However, it's far more reliable.

### Why Nano Banana Over Flux Inpaint?

Originally, I tried fal.ai's image inpainting model `flux-kontext-lora/inpaint`, but the model was hallucinating way too much and completely changing the image. 

Evidently I needed very strict instruction following, so Nano banana was a clear next choice, and it worked wonders. 

## Requirements

- Python 3.10+
- `fal-client` — For Florence 2 API access
- `google-genai` — For Gemini API access
- `Pillow` — Image processing
- `python-dotenv` — Environment variable management

API keys required in `.env`:
```
FAL_KEY=your_fal_key
GOOGLE_API_KEY=your_google_key
```
