import cv2
import os
import shutil

def variance_of_laplacian(image):
    return cv2.Laplacian(image, cv2.CV_64F).var()

def extract_best_frames(video_path, output_dir, target_frames=150):
    # Clean up and recreate output directory
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # We'll evaluate more frames than we need, then pick the best ones.
    # Evaluating every 5th frame gives a good pool without checking all 1619.
    interval = max(1, total_frames // (target_frames * 2)) 
    
    print(f"Evaluating roughly 1 frame every {interval} frames...")

    frame_scores = []
    count = 0

    # Pass 1: Evaluate frames
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if count % interval == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            score = variance_of_laplacian(gray)
            # Store the frame index, the score, and the frame data itself
            frame_scores.append((count, score, frame.copy()))

        count += 1

    cap.release()

    print(f"Evaluated {len(frame_scores)} frames. Selecting the top {target_frames}...")

    # Pass 2: Sort by score (descending) and take the top target_frames
    frame_scores.sort(key=lambda x: x[1], reverse=True)
    best_frames = frame_scores[:target_frames]

    # Pass 3: Re-sort the selected frames chronologically so they remain in order
    best_frames.sort(key=lambda x: x[0])

    # Save them
    for i, (original_idx, score, frame) in enumerate(best_frames):
        filename = os.path.join(output_dir, f"frame_{i:04d}.png")
        cv2.imwrite(filename, frame)

    print(f"Extraction complete. {len(best_frames)} frames saved to {output_dir}/")
    print(f"Lowest accepted blur score: {best_frames[-1][1]:.2f}")
    print(f"Highest accepted blur score: {max([x[1] for x in best_frames]):.2f}")

# Run the updated function
extract_best_frames(video_path="PXL_20261030_142315961.LS.mp4", output_dir="input_images", target_frames=150)