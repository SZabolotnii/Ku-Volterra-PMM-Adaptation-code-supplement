# Mendeley AMR IQ Manuscript Tables

Generated from verification CSV/JSON artifacts.

## Constrained Oracle Calibration

| split         | frames/cell | cells | safe material cells | safe weak cells | median best-safe DeltaB pp | median best-safe DeltaEta pp | max best-safe EVM | top selected variants                                                                       |
| ------------- | ----------- | ----- | ------------------- | --------------- | -------------------------- | ---------------------------- | ----------------- | ------------------------------------------------------------------------------------------- |
| test          | 10          | 84    | 46                  | 38              | 2.844                      | 2.927                        | 0.199             | fast_output_diff_d1_b1 (30), fast_output_diff_d3_b0.005 (13), fast_output_diff_d3_b1 (13)   |
| val           | 10          | 84    | 47                  | 37              | 2.979                      | 3.108                        | 0.199             | fast_output_diff_d1_b1 (35), fast_output_diff_d3_b0.005 (14), fast_output_diff_d1_b0.2 (10) |
| train-sampled | 20          | 84    | 52                  | 32              | 4.659                      | 4.894                        | 0.196             | fast_output_diff_d1_b1 (33), fast_output_diff_d3_b1 (15), fast_output_diff_d3_b0.005 (10)   |

## Feature Dispatch Validation

| protocol      | feature rule                                                             | k | cells | safe cells | material cells | oracle material cells | exact oracle match | median predicted DeltaB pp | mean regret DeltaB pp | max EVM | max worse share | median runtime ratio |
| ------------- | ------------------------------------------------------------------------ | - | ----- | ---------- | -------------- | --------------------- | ------------------ | -------------------------- | --------------------- | ------- | --------------- | -------------------- |
| test LOOCV    | guarded:moments_channel\|fallback:fast_output_diff_d1_b0.05              | 3 | 84    | 84         | 41             | 46                    | 0.440              | 1.608                      | 0.727                 | 0.199   | 0.200           | 0.843                |
| test -> val   | guarded:external:moments_channel_snr\|fallback:fast_output_diff_d1_b0.05 | 3 | 84    | 84         | 44             | 47                    | 0.548              | 2.781                      | 0.491                 | 0.194   | 0.100           | 0.852                |
| val -> test   | guarded:external:moments_channel_snr\|fallback:fast_output_diff_d1_b0.05 | 3 | 84    | 84         | 42             | 46                    | 0.548              | 2.030                      | 0.572                 | 0.197   | 0.100           | 0.837                |
| test -> train | guarded:external:moments_channel_snr\|fallback:fast_output_diff_d1_b0.05 | 3 | 84    | 84         | 51             | 52                    | 0.536              | 3.599                      | 0.844                 | 0.192   | 0.050           | 0.842                |
| val -> train  | guarded:external:moments_channel_snr\|fallback:fast_output_diff_d1_b0.05 | 3 | 84    | 84         | 51             | 52                    | 0.536              | 3.599                      | 0.758                 | 0.186   | 0.050           | 0.834                |
