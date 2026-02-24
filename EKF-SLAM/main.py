import numpy as np
import matplotlib.pyplot as plt
from ekf import EKFSLAM
from sim import MultiLandmarkSim

def main():
    slam = EKFSLAM(
        init_pose=np.array([0.0, 0.0, 0.0]),
        init_cov=np.diag([1e-3, 1e-3, 1e-3])
    )

    Q = np.diag([0.05**2, 0.02**2])
    R = np.diag([0.10**2, (np.deg2rad(2.0))**2])

    landmarks = {
        1: (5.0, 5.0),
        2: (8.0, 0.0),
        3: (3.0, -4.0),
        4: (-2.0, 4.0),
        5: (6.0, -3.0),
    }

    sim = MultiLandmarkSim(
        landmarks=landmarks,
        dt=0.1,
        max_range=8.0,
        sigma_r=0.10,
        sigma_phi_deg=2.0,
        seed=0
    )

    gt_traj = []
    ekf_traj = []

    v_cmd, w_cmd = 1.0, 0.15

    for k in range(300):
        u, obs = sim.step(v_cmd, w_cmd)
        observations = [(lm_id, z, R) for (lm_id, z) in obs]
        slam.step(u, Q, observations)

        gt_traj.append(sim.gt_pose.copy())
        ekf_traj.append(slam.pose().copy())

    gt_traj = np.array(gt_traj)
    ekf_traj = np.array(ekf_traj)

    # Plot trajectories
    plt.figure()
    plt.plot(gt_traj[:,0], gt_traj[:,1], label="GT")
    plt.plot(ekf_traj[:,0], ekf_traj[:,1], label="EKF")
    plt.axis("equal")
    plt.legend()
    plt.title("Trajectory")

    # Plot landmarks
    plt.figure()
    # GT landmarks
    for lm_id, xy in landmarks.items():
        plt.scatter([xy[0]], [xy[1]])
        plt.text(xy[0], xy[1], f"{lm_id}")

    # Estimated landmarks (from state)
    for lm_id, i in slam.id_to_index.items():
        lm = slam.get_landmark(i)
        plt.scatter([lm[0]], [lm[1]])
        plt.text(lm[0], lm[1], f"est{lm_id}")

    plt.axis("equal")
    plt.title("Landmarks: GT vs EKF")
    plt.show()

if __name__ == "__main__":
    main()