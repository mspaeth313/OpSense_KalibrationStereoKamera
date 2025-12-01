import os
import glob
import random
import numpy as np
from find_corners import find_corners
from calibrate_camera import calibrate_from_saved

def main():
    """
    Test the effect of the amount of calibration images on camera calibration accuracy (RMSE).
    Steps:
    1. Get list of all available calibration images in /img/calibration/.. folder
    2. Define a list of the amounts of images to test.
    3. Define the repetitions done for each amount.
    4. Initializes Dictionary with img amounts as keys to store RMSE results
    5. Loop over different numbers of images and save rmse results
    6. Safe rmse_results_camX in numpy structure to store permanently
    7. Print results after run was completed
    Optional: Run plot_rmse_results.py for graphic results
    """

    # 1. Get list of all available calibration images in /img/calibration/.. folder
    all_images_cam1 = sorted(glob.glob('../img/calibration/cam1/*.*'))
    all_images_cam2 = sorted(glob.glob('../img/calibration/cam2/*.*'))

    # 2. Define a list of different amounts of images to test.
    num_images_list = [2, 3, 4, 5, 8, 10, 15, 20]

    # 3. Define the repetitions done for each amount.
    repetitions = 10

    # 4. Initializes Dictionary with img amounts as keys to store RMSE results
    rmse_results_cam1 = {n: [] for n in num_images_list}
    rmse_results_cam2 = {n: [] for n in num_images_list}


    # 5. Loop over different numbers of images and save rmse results
    for n in num_images_list:
        print(f"\nTesting calibration with {n} images per run...")

        for _ in range(repetitions):
            # Randomly sample n images for both cameras
            sample_cam1 = random.sample(all_images_cam1, n)
            sample_cam2 = random.sample(all_images_cam2, n)

            # Detect corners and save temporarily (ADJUST parameters, depending on experiment!!)
            # OUR PARAMETERS:
            # 7 x 10 checkered board
            # 25mm grid size
            find_corners(images_list=sample_cam1, rows=7, columns=10, world_scaling=0.025, save_file='temp_cam1_points.npz')
            find_corners(images_list=sample_cam2, rows=7, columns=10, world_scaling=0.025, save_file='temp_cam2_points.npz')

            # Calibrate and get RMSE
            rmse_cam1, _, _ = calibrate_from_saved('../data/temp_cam1_points.npz')
            rmse_cam2, _, _ = calibrate_from_saved('../data/temp_cam2_points.npz')

            rmse_results_cam1[n].append(rmse_cam1)
            rmse_results_cam2[n].append(rmse_cam2)



    # 6. Safe rmse_results_camX in numpy structure to store permanently
    os.makedirs('../data', exist_ok=True)
    np.savez(f'../data/rmse_results_cam1_cam2_reps{repetitions}.npz', rmse_cam1=rmse_results_cam1, rmse_cam2=rmse_results_cam2)
    print(f'RMSE results saved to ../data/rmse_results_cam1_cam2_reps{repetitions}.npz')

    # 7. Print results after run was completed
    print("\nMean RMSE per number of images (Camera 1):")
    for n in num_images_list:
        print(f"{n} images: mean={np.mean(rmse_results_cam1[n]):.4f}, std={np.std(rmse_results_cam1[n]):.4f}")

    print("\nMean RMSE per number of images (Camera 2):")
    for n in num_images_list:
        print(f"{n} images: mean={np.mean(rmse_results_cam2[n]):.4f}, std={np.std(rmse_results_cam2[n]):.4f}")

    # 8. Plot results
    # Run plot_rmse_results.py manually

if __name__ == "__main__":
    main()