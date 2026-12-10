# MobileNetV1-0.5 Hybrid URAM/BRAM HLS Accelerator (AMD Kria K26)

A Vitis HLS hardware accelerator implementing quantized **INT8 MobileNetV1-0.5** inference on the **AMD Kria K26 SOM (`xck26-sfvc784-2LV-c`)** (KV260 / KR260). Operating at **250 MHz**, the accelerator eliminates off-chip DDR4 weight eviction across all convolutional layers by pinning all 807,648 convolutional weights in UltraRAM (`URAM288`) and isolating intermediate feature maps in a ping-pong buffer architecture with `II = 1` pipelined compute kernels.

---

## Key Architectural Highlights

* **Zero Off-Chip Convolutional Weight Reloads:** All **807,648 INT8 weights** across `Conv2d_0` through `Conv2d_13_pw` (27 of 28 weighted layers) are burst-loaded once via AXI4-Master (`II = 1`) into cyclically reshaped UltraRAM (`factor=8`), delivering 8 parallel weights per clock cycle. Only the final `512 × 1001` classifier (`512,512` weights) streams directly from DDR4.
* **Conflict-Free Ping-Pong Feature Map Staging:** Intermediate activations alternate between two disjoint URAM-backed regions (`uram_fm_ab` and `bram_fm_tmp`, cyclically reshaped by `factor=4`, `latency=2`). `dwconv3x3` always reads from `uram_fm_ab` and writes to `bram_fm_tmp`, while `conv1x1` reads from `bram_fm_tmp` and writes to the opposite ping-pong half of `uram_fm_ab`—eliminating read/write aliasing and DDR4 activation spills.
* **II = 1 Pipelined Compute Engines (250 MHz):** Custom loop interchange, stride-aware halo input tiling, and register/LUTRAM weight caching sustain `II = 1` across `conv3x3`, `dwconv3x3` (16 MACs/cycle), `conv1x1` (16 MACs/cycle across an `8 × 16` tile), `avgpool`, and `fc`.

---

## On-Chip Memory Hierarchy (`XCK26`)

| Buffer | Array Size | Storage & Partitioning (`#pragma HLS`) | Role |
| :--- | :--- | :--- | :--- |
| `uram_weights` | `807,648` (`int8`) | `ram_2p` URAM (`latency=2`), `ARRAY_RESHAPE cyclic factor=8 dim=1` | Static pinned convolutional weights (8 weights/cycle) |
| `uram_fm_ab` | `2 × FM_MAX` | `ram_2p` URAM (`latency=2`), `ARRAY_RESHAPE cyclic factor=4 dim=1` | Ping-pong regions A & B for layer inputs and `conv1x1` outputs |
| `bram_fm_tmp` | `FM_MAX` | `ram_2p` URAM (`latency=2`), `ARRAY_RESHAPE cyclic factor=4 dim=1` | Intermediate depthwise (`dwconv3x3`) & `avgpool` output staging |
| `bram_biases` | `6,473` (`int32`) | `ram_1p` BRAM | Offline-folded BatchNorm / quantization biases |
| `bram_shifts` | `5,472` (`int8`) | `ram_1p` LUTRAM | Per-channel fixed-point requantization bit-shifts |
| `in_pix_buf` | `512 × 8` | `ram_2p` LUTRAM (`latency=1`), `ARRAY_PARTITION complete dim=2` | Local 8-pixel horizontal activation cache inside `conv1x1` |
| `sum_buf` / `acc_buf` | `512` / `1001` (`int32`) | `ram_2p` BRAM (`latency=2`), `ARRAY_PARTITION cyclic factor=4 dim=1` | 8-port stall-free accumulators for `avgpool` and `fc` |

---

## HLS Compute Kernels (`mobilenet_kernels.cpp`)

1. **`conv3x3` (`Conv2d_0`: `3 → 16`, `160×160 → 80×80`, stride 2):**
   * Pre-loads all `16 × 3 × 3 × 3 = 432` weights into completely partitioned registers (`w_local`).
   * Applies loop interchange (`TI → KI → KJ` outer, `TO` unrolled by 16 inner) to broadcast each input pixel across all 16 output accumulators at `II = 1`.
2. **`dwconv3x3` (`Conv2d_1`–`Conv2d_13` depthwise):**
   * Tiles spatial outputs into `8 × 8` blocks (`TILE_H = 8, TILE_W = 8`) with a stride-aware input halo buffer (`17 × 17` max patch) and processes `TC = 2` channels concurrently.
   * Fully unrolls `TC × TILE_W` to execute **16 MACs/cycle** at `II = 1`, followed by fused fixed-point requantization and ReLU6 clamping.
3. **`conv1x1` (`Conv2d_1`–`Conv2d_13` pointwise):**
   * Tiles output channels by `TM = 16` and horizontal pixels by `TP = 8`.
   * Caches `N × 8` input activations into LUTRAM (`in_pix_buf`), fetches 16 weights once per input channel `ti`, and reuses them across all 8 pixels at `II = 1`.
4. **`avgpool` (`5 × 5` Global Average Pool):**
   * Interchanges the spatial (`PIX`) and channel (`CH`, unrolled by 2) loops over a `factor=4` banked BRAM buffer (`sum_buf[512]`), applying round-to-nearest integer division `(sum + HW/2) / HW`.
5. **`fc` (`512 → 1001` Classifier):**
   * Broadcasts each pooled activation across 1,001 class accumulators (`acc_buf[1001]`) while streaming `fc` weights from DDR4 (`gmem2`), writing raw `int32` logits to `gmem0`.

---

## AXI4 Interface Map (`mobilenet_top_0`)

| Port | AXI Bundle | Depth | Description |
| :--- | :--- | :--- | :--- |
| `image` | `m_axi` (`gmem0`) | `76,800` | Input RGB frame (`160 × 160 × 3`, INT8) |
| `logits` | `m_axi` (`gmem0`) | `1,001` | Output raw `int32` classification scores |
| `fm` | `m_axi` (`gmem1`) | `614,400` | External feature-map interface port |
| `weights` | `m_axi` (`gmem2`) | `1,320,160` | `807,648` Conv weights + `512,512` FC weights |
| `biases` | `m_axi` (`gmem3`) | `6,473` | Quantized per-channel biases |
| `shifts` | `m_axi` (`gmem3`) | `5,472` | Per-channel requantization shift values |
| `return` / pointers | `s_axilite` (`ctrl`) | — | Control registers and 64-bit base addresses |

---

## Repository Structure

```text
├── src/
│   ├── mobilenet.h            # Network layer definitions, data types, and helper macros
│   ├── mobilenet_top.cpp      # Top-level AXI interfaces, URAM/BRAM tiers, and ping-pong controller
│   └── mobilenet_kernels.cpp  # Pipelined conv3x3, dwconv3x3, conv1x1, avgpool, and fc kernels
├── bitstream/
│   ├── mobilenet.bit          # 250 MHz Vivado bitstream (xck26-sfvc784-2LV-c)
│   └── mobilenet.hwh          # Hardware handoff metadata (design_1)
├── data/
│   ├── weights.bin            # Quantized INT8 convolutional + FC weights
│   ├── biases.bin             # Quantized INT32 biases
│   ├── shifts.bin             # Per-channel requantization bit-shifts
│   ├── image.bin              # Quantized test input image (160×160×3)
│   └── tf_logits.bin          # Golden TensorFlow reference logits for verification
├── host/
│   └── run_mobilenet.py       # PYNQ host inference & latency benchmark script
└── README.md
