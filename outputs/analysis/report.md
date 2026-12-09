# P2 Quantitative Periodic DoF Discovery Report

- **Dataset**: `dataset/processed/` (143 valid trials across 12 subjects × 12 conditions; `S03_V04_D10` excluded)
- **Identified Core Periodic Set ($\mathcal{D}_{\text{per}}$)**: `hip_pitch, knee, hip_roll, ankle_pitch` (8 DoF bilateral)
- **Identified Balance Regulation Set ($\mathcal{D}_{\text{bal}}$)**: `ankle_roll, hip_yaw` (4 DoF bilateral)

## 1. Overall Lower-Limb Periodicity Scorecard

| Joint | ROM (°) | HER (Phase, K=3) | HER (Welch) | K95 | Tube Width | Orbital Coherence | Phase Mono. | BAS (π) | Within CMC (rm) | Between CMC (std / rm) | Composite | Set |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hip_pitch` | 45.6 | 0.999 | 0.990 | 1.4 | 0.145 | 0.988 | 0.956 | 0.997 | 0.996 | 0.951 / 0.983 | **0.992** | **D_per** |
| `knee` | 59.3 | 0.998 | 0.980 | 2.2 | 0.185 | 0.980 | 0.921 | 0.993 | 0.993 | 0.945 / 0.973 | **0.986** | **D_per** |
| `hip_roll` | 14.1 | 0.990 | 0.951 | 1.8 | 0.363 | 0.924 | 0.898 | 0.943 | 0.979 | 0.812 / 0.899 | **0.939** | **D_per** |
| `ankle_pitch` | 31.2 | 0.926 | 0.895 | 3.8 | 0.289 | 0.943 | 0.937 | 0.961 | 0.978 | 0.871 / 0.909 | **0.935** | **D_per** |
| `ankle_roll` | 8.8 | 0.938 | 0.830 | 3.5 | 0.565 | 0.810 | 0.915 | 0.752 | 0.912 | 0.314 / 0.725 | **0.806** | **D_bal** |
| `hip_yaw` | 10.1 | 0.938 | 0.759 | 3.5 | 0.703 | 0.726 | 0.865 | 0.751 | 0.872 | 0.233 / 0.631 | **0.761** | **D_bal** |

## 2. Composite Score Across Locomotion Regimes

| Joint | Walk Flat (0%) | Walk Incline (5–10%) | Run (6–8 km/h) |
| :--- | :---: | :---: | :---: |
| `hip_pitch` | 0.992 | 0.993 | 0.990 |
| `knee` | 0.989 | 0.984 | 0.986 |
| `hip_roll` | 0.949 | 0.932 | 0.943 |
| `ankle_pitch` | 0.916 | 0.935 | 0.952 |
| `ankle_roll` | 0.795 | 0.786 | 0.858 |
| `hip_yaw` | 0.839 | 0.759 | 0.688 |

## 3. Inter-Joint Phase Locking (Hilbert CRP Deviation Phase)

| Joint Pair | Mean Deviation Phase (deg, lower = tighter lock) |
| :--- | :---: |
| `hip_pitch-knee` | 8.06° |
| `knee-ankle_pitch` | 16.61° |
| `hip_pitch-ankle_pitch` | 14.08° |
| `hip_pitch-hip_roll` | 11.06° |
| `hip_pitch-hip_yaw` | 37.19° |

## 4. Low-Dimensional Manifold Verification (PCA Cumulative VAF)

| Joint Subset | r=1 | r=2 | r=3 | r=4 |
| :--- | :---: | :---: | :---: | :---: |
| Sagittal 6-DoF | 35.12% | 58.68% | 75.66% | 90.66% |
| Sagittal + HipRoll 8-DoF | 36.28% | 61.45% | 74.28% | 85.60% |
| All Lower 12-DoF | 26.27% | 43.97% | 58.59% | 69.40% |

## 5. Auxiliary Floating-Base Pelvis Channels (Reference Only)

| Channel | HER (Phase) | HER (Welch) | Orbital Coherence | Within CMC | Between CMC (std / rm) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pelvis_z` | 0.992 | 0.942 | 0.939 | 0.974 | 0.787 / 0.889 |
| `pelvis_roll` | 0.998 | 0.965 | 0.958 | 0.984 | 0.825 / 0.874 |
| `pelvis_pitch` | 0.978 | 0.589 | 0.622 | 0.795 | 0.019 / 0.628 |

## 6. Sensitivity Across Retargeting Methods (Ferrari Inter-Protocol CMC)

| Joint | Processed Score | M1 Score | M2 Score | Inter-Protocol CMC (Processed vs M1 / M2) |
| :--- | :---: | :---: | :---: | :---: |
| `hip_pitch` | 0.992 | 0.991 | 0.989 | 0.999 / 0.998 |
| `hip_roll` | 0.939 | 0.919 | 0.929 | 0.964 / 0.966 |
| `hip_yaw` | 0.761 | 0.719 | 0.745 | 0.983 / 0.970 |
| `knee` | 0.986 | 0.985 | 0.984 | 0.998 / 0.998 |
| `ankle_pitch` | 0.935 | 0.927 | 0.916 | 0.989 / 0.993 |
| `ankle_roll` | 0.806 | 0.769 | 0.837 | 0.975 / 0.946 |

## 7. Event-Alignment Sensitivity (Piecewise RTO vs Linear Normalization)

| Joint | Δ Within-Subject CMC (Piecewise RTO − Linear) |
| :--- | :---: |
| `hip_pitch` | +0.0001 |
| `hip_roll` | +0.0014 |
| `hip_yaw` | -0.0002 |
| `knee` | -0.0002 |
| `ankle_pitch` | +0.0037 |
| `ankle_roll` | +0.0011 |
