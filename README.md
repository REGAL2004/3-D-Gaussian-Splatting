# **3-D Gaussian Splatting (3DGS)**
This repository contains Python files and supporting folders to create a 3-DGS  of an object using a turntable mechanism. A camera will take time-lapse images of an object on a turntable, and using this repository, you can create a 3-DGS of that object.

## System Requirements:
- CUDA-ready GPU with Compute Capability 7.0+
## Software Requirements
- Conda (for easy environment setup)
- Python libraries [OpenCV, and NumPy]
- CUDA version 12.4
- Visual Studio Installer (C++ Version:)
- Visual Studio Code (Version:)


## Python Framework Used
The high-level framework for building this Python pipeline:

**1. Data Ingestion & Frame Extraction:** Your time-lapse is likely a video file or a raw image sequence. This stage handles loading the media, dropping blurry frames, and extracting a clean sequence of high-resolution images (typically 50–150 frames for a full 360-degree rotation). \
**2. Background Isolation (Masking):** The most critical step for turntable data. Before any 3D processing happens, you must sever the object from its background. Your pipeline will need to run an automated segmentation model (like rembg, U-2-Net, or Segment Anything) across every frame to create binary masks. Only the rotating object can remain visible; the background must be pure black or white. \
**3. Structure from Motion (SfM) & Camera Posing:** With the background gone, the pipeline feeds the masked images into an SfM engine (typically COLMAP, handled via a Python wrapper). The engine analyzes overlapping features on your object to calculate exactly where the camera "was" for every frame, generating a sparse 3D point cloud and a set of spatial coordinates (camera poses). \
**4. Gaussian Initialization:** The SfM engine's sparse point cloud is imported into the Gaussian Splatting environment. Each point in that cloud becomes a "seed" for a 3D Gaussian, initialized with a starting position, color, opacity, and scale. \
**5. Splat Optimization (Training Loop):** This is the core machine learning phase. Your script runs a training loop (usually built in PyTorch) that projects your 3D Gaussians back into 2D space, compares them to your original time-lapse images, calculates the error (loss), and adjusts the Gaussians' properties over thousands of iterations until they match the real photos. \
**6. Export & Rendering:** Once training converges, the pipeline freezes the optimized parameters and exports them—typically as a '.ply' file. You can then load this file into a web viewer (like WebGL) or a custom renderer to view the final 3D object. \


# 'frame_extraction.py'
This fiel is responsible for:
**- Load the Video Stream:** Use OpenCV (cv2.VideoCapture) or a Python wrapper for FFmpeg to open the video file and read its metadata (total frame count, frames per second, and resolution).
**- Calculate the Extraction Interval:** You do not want to extract every single frame of a 60fps video—that creates redundant data and massively inflates processing time. If your video is 15 seconds long at 30fps (450 frames) and you want 150 images, your script should calculate a step size of 3 and only pull every third frame.
**- Assess Frame Clarity (The "Blur Check"):** Turntables can cause motion blur if they spin too fast or if the camera's shutter speed drops. You can programmatically calculate the "Variance of the Laplacian" using OpenCV on each extracted frame. This gives the image a sharpness score. If the score falls below a certain threshold, the script discards it and grabs the next frame instead.
**- Export and Structure:** Save the accepted frames as uncompressed PNGs or high-quality JPEGs into a dedicated input_images/ directory. Name them sequentially (e.g., frame_0001.png, frame_0002.png) so the SfM engine processes them in the correct spatial order.
