# Cache capacity estimates

| level | capacity_bytes | source | b_pred | note |
|---|---|---|---|---|
| L1 | 49152 | latency-curve | 45 | knee between 49152 and 65536 bytes |
| L2 | 786432 | latency-curve | 181 | knee between 786432 and 1048576 bytes |
| L3 | 4194304 | latency-curve | 418 | knee between 4194304 and 6291456 bytes |

Heuristic parameters: jump=1.3, settle=1.1. capacity_bytes is the largest tested working set before the knee (lower bound).
