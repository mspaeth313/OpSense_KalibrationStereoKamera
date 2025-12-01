import numpy as np
import matplotlib.pyplot as plt


def main():
    # 🔹 1. Lade die gespeicherten RMSE-Ergebnisse
    data = np.load('../data/rmse_results_cam1_cam2_reps10.npz', allow_pickle=True)
    rmse_results_cam1 = data['rmse_cam1'].item()  # dict
    rmse_results_cam2 = data['rmse_cam2'].item()  # dict

    # 🔹 2. Definiere die getesteten Bildzahlen
    num_images_list = sorted(rmse_results_cam1.keys())

    # 🔹 3. Berechne Mittelwerte und Standardabweichungen
    means_cam1 = [np.mean(rmse_results_cam1[n]) for n in num_images_list]
    stds_cam1 = [np.std(rmse_results_cam1[n]) for n in num_images_list]

    means_cam2 = [np.mean(rmse_results_cam2[n]) for n in num_images_list]
    stds_cam2 = [np.std(rmse_results_cam2[n]) for n in num_images_list]

    # 🔹 4. Erstelle eine Figur mit zwei Subplots untereinander
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # --- Kamera 1 ---
    axes[0].errorbar(num_images_list, means_cam1, yerr=stds_cam1, fmt='-o',
                     color='blue', capsize=5, label='Mean ± Std')

    # Scatter aller Einzelwerte (Repetitions) mit leichtem Jitter
    for i, n in enumerate(num_images_list):
        y_vals = rmse_results_cam1[n]
        x_vals = np.full(len(y_vals), n) + np.random.uniform(-0.2, 0.2, size=len(y_vals))
        axes[0].scatter(x_vals, y_vals, color='lightblue', alpha=0.7, label='_nolegend_')

    axes[0].set_title("Camera 1 Calibration Accuracy")
    axes[0].set_ylabel("RMSE (Reprojection error)")
    axes[0].grid(True)
    axes[0].legend()

    # --- Kamera 2 ---
    axes[1].errorbar(num_images_list, means_cam2, yerr=stds_cam2, fmt='-s',
                     color='green', capsize=5, label='Mean ± Std')

    for i, n in enumerate(num_images_list):
        y_vals = rmse_results_cam2[n]
        x_vals = np.full(len(y_vals), n) + np.random.uniform(-0.2, 0.2, size=len(y_vals))
        axes[1].scatter(x_vals, y_vals, color='lightgreen', alpha=0.7, label='_nolegend_')

    axes[1].set_title("Camera 2 Calibration Accuracy")
    axes[1].set_xlabel("Number of calibration images")
    axes[1].set_ylabel("RMSE (Reprojection error)")
    axes[1].grid(True)
    axes[1].legend()

    # 🔹 HIER Y-ACHSE FÜR BEIDE SUBPLOTS FESTLEGEN
    for ax in axes:
        ax.set_ylim([0, 1.2])  # <-- deine gewünschten Grenzen


    plt.tight_layout()
    plt.show()

    # 🔹 5. Optional: Drucke die Mittelwerte und Standardabweichungen
    print("\nMean RMSE per number of images (Camera 1):")
    for n in num_images_list:
        print(f"{n} images: mean={np.mean(rmse_results_cam1[n]):.4f}, std={np.std(rmse_results_cam1[n]):.4f}")

    print("\nMean RMSE per number of images (Camera 2):")
    for n in num_images_list:
        print(f"{n} images: mean={np.mean(rmse_results_cam2[n]):.4f}, std={np.std(rmse_results_cam2[n]):.4f}")


if __name__ == "__main__":
    main()