"""
Batch TV Inpaint Runner

Usage:
    python run.py --input_dir ./input_images --output_dir ./output_images --reference ./reference.jpg
"""

import argparse
import os
from pathlib import Path

from tv_inpaint_pipeline import tv_inpaint

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}


def main():
    parser = argparse.ArgumentParser(description='Batch replace TV screens with a reference image')
    parser.add_argument('--input_dir', required=True, help='Directory containing input images')
    parser.add_argument('--output_dir', required=True, help='Directory to save output images')
    parser.add_argument('--reference', required=True, help='Reference image to display on TV screens')
    parser.add_argument('--verbose', action='store_true', help='Print detailed progress')
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    reference_path = args.reference

    # Validate inputs
    if not input_dir.exists():
        print(f"Error: Input directory '{input_dir}' does not exist")
        return 1
    
    if not os.path.exists(reference_path):
        print(f"Error: Reference image '{reference_path}' does not exist")
        return 1

    # Create output directory if needed
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all image files
    image_files = [f for f in input_dir.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS]
    
    if not image_files:
        print(f"No images found in '{input_dir}'")
        return 0

    print(f"Found {len(image_files)} image(s) to process")
    print(f"Reference image: {reference_path}")
    print(f"Output directory: {output_dir}")
    print("=" * 50)

    success_count = 0
    error_count = 0
    errors = []

    for i, image_path in enumerate(image_files, 1):
        # Build output filename: name_edited.ext
        output_name = f"{image_path.stem}_edited{image_path.suffix}"
        output_path = output_dir / output_name

        print(f"[{i}/{len(image_files)}] Processing: {image_path.name}")

        try:
            result = tv_inpaint(
                input_image_path=str(image_path),
                reference_image_path=reference_path,
                output_image_path=str(output_path),
                verbose=args.verbose
            )
            
            if result is None:
                print(f"  ⚠ No TV found in {image_path.name}")
                errors.append((image_path.name, "No TV screens detected"))
                error_count += 1
            else:
                print(f"  ✓ Saved: {output_name}")
                success_count += 1
                
        except Exception as e:
            print(f"  ✗ Error: {e}")
            errors.append((image_path.name, str(e)))
            error_count += 1

    # Summary
    print("=" * 50)
    print(f"Complete! {success_count} succeeded, {error_count} failed")
    
    if errors:
        print("\nErrors:")
        for filename, error in errors:
            print(f"  - {filename}: {error}")

    return 0 if error_count == 0 else 1


if __name__ == "__main__":
    exit(main())
