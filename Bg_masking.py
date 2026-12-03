import os
import cv2
import numpy as np
from rembg import remove, new_session
from PIL import Image

def mask_turntable_frames(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    # Step 1: Model Initialization
    # We load the AI model ('u2net') once before the loop begins to save time and memory.
    print("Initializing U-2-Net AI session...")
    session = new_session("u2net")
    
    # Step 2: Batch Iteration Pipeline
    image_files = sorted([f for f in os.listdir(input_dir) if f.endswith('.png')])
    print(f"Found {len(image_files)} frames. Starting inference...")
    
    for filename in image_files:
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)
        
        # Load image using PIL (preferred format for rembg)
        input_img = Image.open(input_path)
        
        # Step 3: Inference (Mask Generation)
        # Generates a raw RGBA image where the background is transparent
        raw_cutout = remove(input_img, session=session)
        
        # Convert the PIL image to a NumPy array for OpenCV processing
        cutout_array = np.array(raw_cutout)
        
        # Extract just the alpha (transparency) channel (0 = background, 255 = object)
        alpha_channel = cutout_array[:, :, 3]
        
        # Step 4: Post-Processing & Clean-up
        # Create a 5x5 pixel kernel for morphological operations
        kernel = np.ones((5, 5), np.uint8)
        
        # MORPH_CLOSE: Fills in tiny black holes inside the white object mask
        alpha_closed = cv2.morphologyEx(alpha_channel, cv2.MORPH_CLOSE, kernel)
        
        # MORPH_OPEN: Erases tiny white floating pixels in the black background
        alpha_cleaned = cv2.morphologyEx(alpha_closed, cv2.MORPH_OPEN, kernel)
        
        # Step 5: Composite and Export
        # Replace the raw alpha channel with our cleaned-up version
        cutout_array[:, :, 3] = alpha_cleaned
        
        # Convert back from RGBA (PIL/NumPy standard) to BGRA (OpenCV standard) for saving
        final_bgra = cv2.cvtColor(cutout_array, cv2.COLOR_RGBA2BGRA)
        
        # Save the transparent image
        cv2.imwrite(output_path, final_bgra)
        print(f"Masked and saved: {filename}")
        
    print(f"Masking complete. {len(image_files)} transparent images saved to {output_dir}/")

# Run the function
mask_turntable_frames(input_dir="input_images", output_dir="masked_images")