# Benchmarks and validation

The reference platform was a Ryzen AI 9 HX 470 with Radeon 890M and AMD XDNA2, Fedora 45, kernel 7.3.4 and XRT 2.27. [Checksums of the measured plugin and model](../tests/verified-installed.sha256)

## Power, CPU headroom and throughput

We compared CPU, GPU/MIGraphX, NPU and a recording with the filter off. The four modes used the same repeating source clip within each block. Each measurement covered a full 16-second loop after warm-up during local recording in an isolated OBS profile. The clipped workloads used VAAPI with the same output resolution, frame rate and encoder settings within each group. In the six-source scene, five smaller sources were placed over a full-canvas source.

| Recording | Backend | APU power | CPU core power | Fresh masks/s | APU energy per fresh mask | Render / encode skips |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1080p30, one source | NPU | 13.0 W | 1.6 W | 30.0 | 434 mJ | 0 / 0 |
| 1080p30, one source | CPU | 41.0 W | 29.8 W | 30.0 | 1,366 mJ | 0 / 0 |
| 1080p30, one source | GPU | 37.9 W | 11.8 W | 30.0 | 1,263 mJ | 0 / 0 |
| 1080p60, one source | NPU | 15.2 W | 2.0 W | 57.7 | 264 mJ | 0 / 0 |
| 1080p60, one source | CPU | 44.8 W | 33.8 W | 42.8 | 1,048 mJ | 0 / 0 |
| 1080p60, one source | GPU | 54.8 W | 16.0 W | 59.4 | 924 mJ | 0 / 0 |
| 1440p60 AV1, one source | NPU | 17.4 W | 2.9 W | 58.0 | 301 mJ | 1 / 1 |
| 1440p60 AV1, one source | CPU | 45.3 W | 33.5 W | 42.2 | 1,074 mJ | 0 / 0 |
| 1440p60 AV1, one source | GPU | 55.1 W | 16.4 W | 59.4 | 927 mJ | 0 / 0 |
| 1080p60, six sources | NPU | 44.4 W | 18.1 W | 76.1 | 585 mJ | 7 / 7 |
| 1080p60, six sources | CPU | 52.0 W | 33.7 W | 48.5 | 1,073 mJ | 3 / 3 |
| 1080p60, six sources | GPU | 54.0 W | 21.8 W | 73.0 | 741 mJ | 8 / 8 |

Mask rates for the six-source scene are totals across all sources. Power readings include rendering, decoding and recording. The machine was measured at the APU, so the display and power supply are outside that figure. AMD SMU and RAPL package measurements agreed within 0.78 W across the 56 valid recordings. NPU activity was verified with the kernel driver and the SMU IPU counter. [Per-run observations and scenario summaries](../tests/energy.json)

At 1440p60, the NPU reduced APU power by 61.5% vs CPU and 68.3% vs GPU, averaging differences within matching blocks. Energy per fresh mask fell by 72.0% vs CPU and 67.6% vs GPU. The lower CPU core power indicates that the CPU was doing less work. It is a hardware power measurement, and no estimate of the number of CPU cores freed is made.

## Latency and several masks per submission

- Three-frame submissions achieved about 84 device-computed frames/s in the direct benchmark, compared with about 74 for two-frame submissions. This is NPU throughput; the host publishes masks on OBS render ticks.
- In a 1,200-frame single-frame hardware test, p95 was 18.513 ms and the maximum was 19.250 ms. The early baseline p95 was 33.18–33.40 ms. The optimized device image uses 25 rather than 39 AIE configurations. [Hardware benchmark](../tests/xdna-single-30.json)
- In the final installed OBS check, one source yielded 361 masks at 30 fps and 708 at 60 fps. Six sources yielded 159–161 masks each in one recording. Capture-to-mask upload p95 was 33.77, 50.33 and 50.52–51.06 ms respectively. Each check recorded zero render and encode skips. [One source at 30 fps](../tests/installed-obs-30.json) · [One source at 60 fps](../tests/installed-obs-60.json) · [Six sources](../tests/installed-six-60.json)
- At the 30 fps camera cadence with OBS output at 60 fps, an additional check measured about 15 fresh masks/s and p95 near 33.5 ms. OBS reused the latest mask between updates.
- An independent DPDFNet 8 audio load could open a second NPU context. In concurrent tests, its command latency reached 24.9 ms and the audio service moved to CPU after exceeding its 20 ms response deadline. Keep this in mind when sharing the NPU with audio workloads.
