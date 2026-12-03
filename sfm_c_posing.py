import os
import subprocess
import shutil

def run_colmap_command(command, args):
    """Helper function to execute COLMAP commands."""
    # Explicitly call colmap.bat for Windows compatibility
    cmd = ["colmap.bat", command] + args
    print(f"\n--- Running: {' '.join(cmd)} ---")
    try:
        # shell=True is often required on Windows to properly execute .bat files via Python
        subprocess.check_call(cmd, shell=True)
    except subprocess.CalledProcessError as e:
        print(f"\n[ERROR] COLMAP failed on step: {command}")
        print(f"Error details: {e}")
        exit(1)

def run_sfm_pipeline(image_dir, project_dir):
    # Step 1: Workspace Initialization
    db_path = os.path.join(project_dir, "database.db")
    sparse_dir = os.path.join(project_dir, "sparse")
    
    # Clean up previous runs if they exist
    if os.path.exists(project_dir):
        shutil.rmtree(project_dir)
    
    os.makedirs(project_dir, exist_ok=True)
    os.makedirs(sparse_dir, exist_ok=True)

    print("Step 1: Workspace initialized.")

    # Step 2: Feature Extraction
    # --ImageReader.single_camera 1 forces COLMAP to assume all images share 
    # the exact same lens and focal length, which is true for a time-lapse.
    run_colmap_command("feature_extractor", [
        "--database_path", db_path,
        "--image_path", image_dir,
        "--ImageReader.single_camera", "1",
        "--ImageReader.camera_model", "SIMPLE_PINHOLE"
    ])

    # Step 3: Sequential Feature Matching
    # Ideal for turntable setups. It only matches frames to their immediate 
    # chronological neighbors rather than comparing frame 1 to frame 100.
    run_colmap_command("sequential_matcher", [
        "--database_path", db_path
    ])

    # Step 4 & 5: Sparse Reconstruction & Gaussian Formatting
    # This solves the 3D scene and exports the geometry.
    run_colmap_command("mapper", [
        "--database_path", db_path,
        "--image_path", image_dir,
        "--output_path", sparse_dir
    ])

    print("\n========================================")
    print("COLMAP Pipeline Complete!")
    print(f"Check the '{sparse_dir}/0' folder.")
    print("You should see cameras.bin, images.bin, and points3D.bin.")
    print("========================================")

# Run the pipeline
# Point image_dir to the folder where you saved the output from Step 2
run_sfm_pipeline(image_dir="masked_images", project_dir="colmap_workspace")