import os
import glob
import random
import numpy as np
import matplotlib.pyplot as plt
from find_corners import find_corners
from calibrate_camera import calibrate_from_saved  # Dein existierendes Kalibrierungsmodul

def main():
    """
    Test the effect of the number of calibration images on camera calibration accuracy (RMSE).
    Steps:
    1. Load all available calibration images.
    2. Define a list of different numbers of images to test.
    3. For each number, randomly sample images multiple times to get statistics.
    4. Perform calibration for each sample and store the RMSE.
    5. Plot the mean RMSE and its variation vs. number of images.
    """

    # 1️⃣ Load all images from folder
    all_images_cam1 = sorted(glob.glob('../img/calibration/cam1/*.*'))
    all_images_cam2 = sorted(glob.glob('../img/calibration/cam2/*.*'))

    # 2️⃣ Define number of images to test
    num_images_list = [2, 4, 6, 10, 12, 15, 20]  # adjust according to your dataset

    # 3️⃣ Dictionary to store RMSE results
    rmse_results_cam1 = {n: [] for n in num_images_list}
    rmse_results_cam2 = {n: [] for n in num_images_list}

    repetitions = 20  # Number of random samples per image count

    # 4️⃣ Loop over different numbers of images
    for n in num_images_list:
        print(f"\nTesting calibration with {n} images per run...")

        for _ in range(repetitions):
            # Randomly sample n images for both cameras
            sample_cam1 = random.sample(all_images_cam1, n)
            sample_cam2 = random.sample(all_images_cam2, n)

            # Detect corners and save temporarily
            find_corners(images_names=sample_cam1, rows=7, columns=10, world_scaling=0.025, save_file='temp_cam1_points.npz')
            find_corners(images_names=sample_cam2, rows=7, columns=10, world_scaling=0.025, save_file='temp_cam2_points.npz')

            # Calibrate and get RMSE
            rmse_cam1, _, _ = calibrate_from_saved('../data/temp_cam1_points.npz')
            rmse_cam2, _, _ = calibrate_from_saved('../data/temp_cam2_points.npz')

            rmse_results_cam1[n].append(rmse_cam1)
            rmse_results_cam2[n].append(rmse_cam2)

    os.makedirs('../data', exist_ok=True)
    np.savez(f'../data/rmse_results_cam1_cam2_reps{repetitions}.npz', rmse_cam1=rmse_results_cam1, rmse_cam2=rmse_results_cam2)
    print("RMSE results saved to 'rmse_results_cam1_cam2.npz'")

    print("\nMean RMSE per number of images (Camera 1):")
    for n in num_images_list:
        print(f"{n} images: mean={np.mean(rmse_results_cam1[n]):.4f}, std={np.std(rmse_results_cam1[n]):.4f}")

    print("\nMean RMSE per number of images (Camera 2):")
    for n in num_images_list:
        print(f"{n} images: mean={np.mean(rmse_results_cam2[n]):.4f}, std={np.std(rmse_results_cam2[n]):.4f}")

if __name__ == "__main__":
    main()