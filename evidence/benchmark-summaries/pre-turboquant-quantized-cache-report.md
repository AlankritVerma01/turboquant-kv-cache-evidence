# Quantized Cache Benchmark Report

- Runs loaded: `4`
- Focus backend: `turboquant`

## smollm2-short

- Model: `HuggingFaceTB/SmolLM2-135M-Instruct`
- Prompt tokens: `2`
- Prompt token target: `n/a`
- Max new tokens: `10`
- Warmup iterations: `2`
- Measurement iterations: `5`

### Latency And Runtime Memory

| Backend | Cache Type | Mean latency (s) | Tok/s | Peak alloc delta (MiB) | Runtime delta mean (GB) | Runtime delta peak (GB) | Runtime delta AUC (GB*s) | Delta vs dynamic | Matches dynamic output |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| dynamic | DynamicCache | 0.104 | 95.717 | 0.739 | 0.000 | 0.000 | 0.000 | +0.0% | yes |
| quanto | QuantizedCache | 0.150 | 66.761 | 0.680 | 0.000 | 0.000 | 0.000 | +43.4% | no |
| hqq | QuantizedCache | 0.293 | 34.182 | 0.680 | 0.000 | 0.000 | 0.000 | +180.0% | no |

### Cache Storage

| Backend | Cache footprint (MiB) | Cache bytes/token | Cache seq length | Mean runtime memory used (GB) | Peak runtime memory used (GB) | Generated text |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| dynamic | 0.242 | 23040.0 | 11 | 3.162 | 3.162 | `The cat's whiskers are also a sign of anxiety.` |
| quanto | 0.026 | 2443.6 | 11 | 3.162 | 3.162 | `The cat's whiskers are also a key part of its` |
| hqq | 0.104 | 9949.1 | 11 | 3.162 | 3.162 | `The cat's whiskers are also visible, and the fur` |

- Fastest backend by mean latency: `dynamic` at `0.104s`
- Smallest cache footprint: `quanto` at `0.026 MiB`

## smollm2-longer

- Model: `HuggingFaceTB/SmolLM2-135M-Instruct`
- Prompt tokens: `22`
- Prompt token target: `n/a`
- Max new tokens: `64`
- Warmup iterations: `2`
- Measurement iterations: `5`

### Latency And Runtime Memory

| Backend | Cache Type | Mean latency (s) | Tok/s | Peak alloc delta (MiB) | Runtime delta mean (GB) | Runtime delta peak (GB) | Runtime delta AUC (GB*s) | Delta vs dynamic | Matches dynamic output |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| dynamic | DynamicCache | 0.611 | 104.786 | 2.352 | 0.000 | 0.000 | 0.000 | +0.0% | yes |
| quanto | QuantizedCache | 0.975 | 65.646 | 1.268 | 0.000 | 0.000 | 0.000 | +59.6% | no |
| hqq | QuantizedCache | 1.854 | 34.528 | 1.438 | 0.000 | 0.000 | 0.000 | +203.5% | no |

### Cache Storage

| Backend | Cache footprint (MiB) | Cache bytes/token | Cache seq length | Mean runtime memory used (GB) | Peak runtime memory used (GB) | Generated text |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| dynamic | 1.868 | 23040.0 | 85 | 3.163 | 3.163 | `Write a detailed paragraph about why cats use their whiskers to navigate tight spaces and detect ...` |
| quanto | 0.096 | 1183.6 | 85 | 3.162 | 3.162 | `Write a detailed paragraph about why cats use their whiskers to navigate tight spaces and detect ...` |
| hqq | 0.742 | 9148.2 | 85 | 3.162 | 3.162 | `Write a detailed paragraph about why cats use their whiskers to navigate tight spaces and detect ...` |

- Fastest backend by mean latency: `dynamic` at `0.611s`
- Smallest cache footprint: `quanto` at `0.096 MiB`

## memory-context-512

- Model: `HuggingFaceTB/SmolLM2-135M-Instruct`
- Prompt tokens: `526`
- Prompt token target: `512`
- Max new tokens: `128`
- Warmup iterations: `2`
- Measurement iterations: `5`

### Latency And Runtime Memory

| Backend | Cache Type | Mean latency (s) | Tok/s | Peak alloc delta (MiB) | Runtime delta mean (GB) | Runtime delta peak (GB) | Runtime delta AUC (GB*s) | Delta vs dynamic | Matches dynamic output |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| dynamic | DynamicCache | 1.186 | 107.950 | 18.647 | 0.013 | 0.013 | 0.015 | +0.0% | yes |
| quanto | QuantizedCache | 1.944 | 65.835 | 11.440 | 0.000 | 0.000 | 0.001 | +64.0% | yes |
| hqq | QuantizedCache | 4.377 | 29.241 | 11.440 | 0.001 | 0.004 | 0.005 | +269.2% | yes |

### Cache Storage

| Backend | Cache footprint (MiB) | Cache bytes/token | Cache seq length | Mean runtime memory used (GB) | Peak runtime memory used (GB) | Generated text |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| dynamic | 14.348 | 23040.0 | 653 | 3.192 | 3.193 | `Cats use their whiskers to sense nearby surfaces, judge narrow openings, and detect small changes...` |
| quanto | 0.304 | 488.1 | 653 | 3.180 | 3.180 | `Cats use their whiskers to sense nearby surfaces, judge narrow openings, and detect small changes...` |
| hqq | 5.422 | 8706.2 | 653 | 3.174 | 3.177 | `Cats use their whiskers to sense nearby surfaces, judge narrow openings, and detect small changes...` |

- Fastest backend by mean latency: `dynamic` at `1.186s`
- Smallest cache footprint: `quanto` at `0.304 MiB`

## memory-context-2048

- Model: `HuggingFaceTB/SmolLM2-135M-Instruct`
- Prompt tokens: `2062`
- Prompt token target: `2048`
- Max new tokens: `256`
- Warmup iterations: `2`
- Measurement iterations: `5`

### Latency And Runtime Memory

| Backend | Cache Type | Mean latency (s) | Tok/s | Peak alloc delta (MiB) | Runtime delta mean (GB) | Runtime delta peak (GB) | Runtime delta AUC (GB*s) | Delta vs dynamic | Matches dynamic output |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| dynamic | DynamicCache | 2.250 | 113.793 | 73.046 | 0.098 | 0.102 | 0.221 | +0.0% | yes |
| quanto | QuantizedCache | 3.912 | 65.444 | 44.745 | 0.045 | 0.048 | 0.178 | +73.9% | yes |
| hqq | QuantizedCache | 9.770 | 26.202 | 44.745 | 0.005 | 0.040 | 0.045 | +334.3% | yes |

### Cache Storage

| Backend | Cache footprint (MiB) | Cache bytes/token | Cache seq length | Mean runtime memory used (GB) | Peak runtime memory used (GB) | Generated text |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| dynamic | 50.911 | 23040.0 | 2317 | 3.309 | 3.313 | `Cats use their whiskers to sense nearby surfaces, judge narrow openings, and detect small changes...` |
| quanto | 0.913 | 413.3 | 2317 | 3.258 | 3.261 | `Cats use their whiskers to sense nearby surfaces, judge narrow openings, and detect small changes...` |
| hqq | 19.133 | 8658.6 | 2317 | 3.214 | 3.249 | `Cats use their whiskers to sense nearby surfaces, judge narrow openings, and detect small changes...` |

- Fastest backend by mean latency: `dynamic` at `2.250s`
- Smallest cache footprint: `quanto` at `0.913 MiB`
