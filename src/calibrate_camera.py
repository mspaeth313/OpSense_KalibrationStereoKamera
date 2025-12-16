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


def calibrate_stereo_from_saved(save_file_cam1, save_file_cam2):
    data_cam1 = np.load(save_file_cam1, allow_pickle=True)
    objpoints_cam1 = [x for x in data_cam1['objpoints']]
    imgpoints_cam1 = [x for x in data_cam1['imgpoints']]
    width = int(data_cam1['width'])
    height = int(data_cam1['height'])

    ret_cam1, mtx_cam1, dist_cam1, rvecs_cam1, tvecs_cam1 = cv.calibrateCamera(
        objpoints_cam1, imgpoints_cam1, (width, height), None, None
    )

    data_cam2 = np.load(save_file_cam2, allow_pickle=True)
    objpoints_cam2 = [x for x in data_cam2['objpoints']]
    imgpoints_cam2 = [x for x in data_cam2['imgpoints']]
    #width_cam2 = int(data_cam2['width'])
    #height_cam2 = int(data_cam2['height'])

    ret_cam2, mtx_cam2, dist_cam2, rvecs_cam2, tvecs_cam2 = cv.calibrateCamera(
        objpoints_cam2, imgpoints_cam2, (width, height), None, None
    )

    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 100, 0.0001)
    stereocalibration_flags = cv.CALIB_FIX_INTRINSIC

    ret, CM1, dist1, CM2, dist2, R, T, E, F = cv.stereoCalibrate(objpoints_cam1, imgpoints_cam1, imgpoints_cam2, mtx_cam1,
                                                                 dist_cam1,mtx_cam2, dist_cam2, (width, height), criteria=criteria,
                                                                 flags=stereocalibration_flags)

    print('--- Stereo Kalibrierung abgeschlossen ---')
    print('RMSE:', ret)
    print('Rotationsmatrix:\n', R)
    print('Translationsmatrix:', T)
    return ret, CM1, dist1, CM2, dist2, R, T, E, F






if __name__ == "__main__":
    calibrate_from_saved(save_file='../data/temp_cam1_points.npz')
    calibrate_from_saved(save_file='../data/temp_cam2_points.npz')