# Prediction error and GFLOPS penalty

| level | capacity source | C_bytes | b_pred | N | b_best | rel_tile_error | tile_used_for_GFLOPS_pred | GFLOPS_best | GFLOPS_pred | penalty | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 | latency-curve | 49152 | 45 | 256 | 128 | 0.648 | 48 | 27.013 | 22.039 | 0.184 |  |
| L1 | latency-curve | 49152 | 45 | 512 | 192 | 0.766 | 48 | 25.576 | 21.955 | 0.142 |  |
| L1 | latency-curve | 49152 | 45 | 1024 | 128 | 0.648 | 48 | 22.463 | 21.126 | 0.059 |  |
| L1 | latency-curve | 49152 | 45 | 2048 | 64 | 0.297 | 48 | 19.949 | 19.604 | 0.017 |  |
| L2 | latency-curve | 786432 | 181 | 256 | 128 | 0.414 | 192 | 27.013 | 25.465 | 0.057 |  |
| L2 | latency-curve | 786432 | 181 | 512 | 192 | 0.057 | 192 | 25.576 | 25.576 | 0.000 |  |
| L2 | latency-curve | 786432 | 181 | 1024 | 128 | 0.414 | 192 | 22.463 | 17.439 | 0.224 |  |
| L2 | latency-curve | 786432 | 181 | 2048 | 64 | 1.828 | 192 | 19.949 | 10.541 | 0.472 |  |
| L3 | latency-curve | 4194304 | 418 | 256 | 128 | 2.266 | 256 | 27.013 | 17.166 | 0.365 | outside tested range |
| L3 | latency-curve | 4194304 | 418 | 512 | 192 | 1.177 | 256 | 25.576 | 25.104 | 0.018 | outside tested range |
| L3 | latency-curve | 4194304 | 418 | 1024 | 128 | 2.266 | 256 | 22.463 | 15.743 | 0.299 | outside tested range |
| L3 | latency-curve | 4194304 | 418 | 2048 | 64 | 5.531 | 256 | 19.949 | 11.337 | 0.432 | outside tested range |
