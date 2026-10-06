# Performance

`python -m core.loadtest` against the full Docker stack (API + worker + Postgres 16) after the demo, 10 s per level, as the viewer:
`GET /v1/fleet/availability` (an aggregate over 10,002 devices) and `GET /v1/settlements/{id}` (12 lines).

Hardware: arm64, 12 cores, Darwin (client and server on the same machine)

| Concurrency | Requests | Throughput | p50 | p95 | p99 | Errors |
|---|---|---|---|---|---|---|
| 1 | 823 | 82.2 req/s | 15.0 ms | 26.3 ms | 29.4 ms | 0.00% |
| 8 | 3049 | 304.3 req/s | 25.8 ms | 40.6 ms | 52.8 ms | 0.00% |
| 32 | 2215 | 219.8 req/s | 103.8 ms | 133.3 ms | 167.0 ms | 0.00% |

Heavy calls, measured in the demo: the 60-day history and calibration about 1.5 s on first use (cached per fleet), the deliverable's 300 draws about 1.3 s, the dispatch LP 0.03 s, an event run through the simulated day 0.1 s per variant. The fleet generation job writes 10,000 devices, 10,000 capabilities and 25,920 telemetry rows.
