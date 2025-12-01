import cv2 as cv
import numpy as np

def calibrate_from_saved(save_file):
    data = np.load(save_file, allow_pickle=True)
    objpoints = [x for x in data['objpoints']]
    imgpoints = [x for x in data['imgpoints']]
    width = int(data['width'])
    height = int(data['height'])

    ret, mtx, dist, rvecs, tvecs = cv.calibrateCamera(
        objpoints, imgpoints, (width, height), None, None
    )

    print('--- Kalibrierung abgeschlossen ---')
    print('RMSE:', ret)
    print('Kameramatrix:\n', mtx)
    print('Verzerrungskoeffizienten:', dist)
    return ret, mtx, dist






if __name__ == "__main__":
    calibrate_from_saved(save_file='../data/temp_cam1_points.npz')
    calibrate_from_saved(save_file='../data/temp_cam2_points.npz')