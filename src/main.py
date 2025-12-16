import os
import glob
import random
import numpy as np
from find_corners import find_corners
from calibrate_camera import calibrate_from_saved
from calibrate_camera import calibrate_stereo_from_saved
import cv2.aruco as aruco
import cv2 as cv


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

    #Paramtrier was gemacht werden soll:
    MonoKalibrierung = False
    Stereokalibrierung = True

    # 1. Get list of all available calibration images in /img/calibration/.. folder
    all_images_cam1 = sorted(glob.glob('../img/calibration/cam1/*.*'))
    all_images_cam2 = sorted(glob.glob('../img/calibration/cam2/*.*'))

    # 2. Define a list of different amounts of images to test.
    # num_images_list = [2, 3, 4, 5, 8, 10, 20]
    num_images_list = [5]

    # 3. Define the repetitions done for each amount.
    repetitions = 1

    # 4. Initializes Dictionary with img amounts as keys to store RMSE results
    rmse_results_cam1 = {n: [] for n in num_images_list}
    rmse_results_cam2 = {n: [] for n in num_images_list}


    # 5. Loop over different numbers of images and save rmse results
    for n in num_images_list:
        print(f"\nTesting calibration with {n} images per run...")

        for _ in range(repetitions):

            # Randomly sample n images for both cameras
            indices = random.sample(range(len(all_images_cam1)), n)
            sample_cam1 = [all_images_cam1[i] for i in indices]
            sample_cam2 = [all_images_cam2[i] for i in indices]

            # Detect corners and save temporarily (ADJUST parameters, depending on experiment!!)
            # OUR PARAMETERS:
            # 7 x 10 checkered board
            # 25mm grid size
            find_corners(images_list=sample_cam1, rows=7, columns=10, world_scaling=0.025, save_file='temp_cam1_points.npz')
            find_corners(images_list=sample_cam2, rows=7, columns=10, world_scaling=0.025, save_file='temp_cam2_points.npz')


            # Calibrate seperate cameras and get RMSE
            if MonoKalibrierung:
                rmse_cam1, _, _ = calibrate_from_saved('../data/temp_cam1_points.npz')
                rmse_cam2, _, _ = calibrate_from_saved('../data/temp_cam2_points.npz')

                rmse_results_cam1[n].append(rmse_cam1)
                rmse_results_cam2[n].append(rmse_cam2)

            # Calibrate Stereo
            if Stereokalibrierung:
                ret, CM1, dist1, CM2, dist2, R, T, E, F = calibrate_stereo_from_saved('../data/temp_cam1_points.npz', '../data/temp_cam2_points.npz')

                # Projektionsmatrizen für Triangulation
                P1 = CM1 @ np.hstack((np.eye(3), np.zeros((3, 1))))
                P2 = CM2 @ np.hstack((R, T))

                # --- Lade die Bilder ---
                imgL = cv.imread('../img/distance/Camera1_105345.png')
                imgR = cv.imread('../img/distance/Camera2_105345.png')

                grayL = cv.cvtColor(imgL, cv.COLOR_BGR2GRAY)
                grayR = cv.cvtColor(imgR, cv.COLOR_BGR2GRAY)

                # --- ArUco Setup ---
                aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
                parameters = aruco.DetectorParameters()

                # Marker in beiden Bildern detektieren
                cornersL, idsL, _ = aruco.detectMarkers(grayL, aruco_dict, parameters=parameters)
                cornersR, idsR, _ = aruco.detectMarkers(grayR, aruco_dict, parameters=parameters)

                aruco.drawDetectedMarkers(imgL, cornersL, idsL)
                aruco.drawDetectedMarkers(imgR, cornersR, idsR)
                cv.imshow("Left Image", cv.resize(imgL, None, fx=0.3, fy=0.3, interpolation=cv.INTER_AREA))
                cv.imshow("Right Image", cv.resize(imgR, None, fx=0.3, fy=0.3, interpolation=cv.INTER_AREA))
                cv.waitKey(0)
                cv.destroyAllWindows()

                if idsL is None or idsR is None:
                    print("Marker in einem der Bilder nicht gefunden!")
                    exit()

                # --- Wir nehmen nur den ersten Marker (Index 0) ---
                ptsL = cornersL[0][0]  # 4x2 Array
                ptsR = cornersR[0][0]  # 4x2 Array

                # Konvertiere zu float32 und transpose für cv2.triangulatePoints
                ptsL_h = ptsL.T.astype(np.float32)
                ptsR_h = ptsR.T.astype(np.float32)

                # --- Triangulation ---
                points_4d = cv.triangulatePoints(P1, P2, ptsL_h, ptsR_h)
                points_3d = points_4d[:3] / points_4d[3]  # 3x4 Matrix, X/Y/Z der Marker Ecken

                print("3D-Koordinaten der Marker-Ecken (Meter):")
                print(points_3d)

                # --- Distanz zum Marker (Mittelwert der Ecken)
                distances = np.linalg.norm(points_3d, axis=0)
                print("Abstand zum Marker (Meter):", np.mean(distances))



    if MonoKalibrierung:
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


    if Stereokalibrierung:
        print("Stereo Done")



if __name__ == "__main__":
    main()