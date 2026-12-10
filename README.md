# FPGA

## Platform

AMD Kria K26 SOM (`xck26-sfvc784-2LV-c` — KV260 / KR260), PYNQ Linux (`ubuntu@192.168.10.2`)

## Software prerequisites

AMD Vitis HLS & Vivado Design Suite (2026.2)

## Directly run the demo on the FPGA

This example lets you run our prebuilt **250 MHz** bitstream and quantized parameter binaries directly on the Kria board. The host script (`run_mobilenet.py`) runs on the embedded ARM Cortex-A53 processor: it allocates contiguous CMA memory buffers, loads the quantized weights, biases, shifts, and input image, configures the programmable logic with `mobilenet.bit`, triggers `mobilenet_top_0` over AXI4-Lite, and verifies the output logits against `tf_logits.bin`.

### 1. Transfer files to the board (Host CMD Terminal)

From your host command prompt, copy the bitstream, hardware handoff file, and parameter binaries to the board:

```bash
scp design_1_wrapper.bit ubuntu@192.168.10.2:~/mobilenet.bit
scp design_1.hwh ubuntu@192.168.10.2:~/mobilenet.hwh
scp image.bin weights.bin shifts.bin tf_logits.bin biases.bin ubuntu@192.168.10.2:/home/ubuntu/

### 2. Run the demo (PuTTY / SSH Terminal)

Connect to the board (`ubuntu@192.168.10.2`) via PuTTY and run:

```bash
python3 /home/ubuntu/run_mobilenet.py
```

You should see output reporting buffer allocation, overlay programming, hardware execution latency (`~111.32 ms` / `8.98 FPS`), and Top-1 classification parity (`Class 505`) with `tf_logits.bin`.

---

## Build the bitstream and weights from scratch

Our MobileNetV1-0.5 FPGA accelerator is written in synthesizable C++ for Vitis HLS. Deploying from source follows three stages:

1. **Vitis HLS:** Synthesize the C++ source (`mobilenet_top` and `mobilenet_kernels`) into RTL Verilog and export it as a Vivado IP core.
2. **Vivado:** Integrate the exported IP (`mobilenet_top_0`) with the Zynq UltraScale+ MPSoC at **250 MHz** to generate the bitstream (`.bit`) and hardware handoff file (`.hwh`).
3. **Host:** Transfer the `.bit`, `.hwh`, and quantized `.bin` files to the Kria board and execute `run_mobilenet.py` on the ARM core via PYNQ.

### 1. Vitis HLS

The C++ source files (`mobilenet.h`, `mobilenet_top.cpp`, `mobilenet_kernels.cpp`) are located in `./src/`. The Vitis HLS flow consists of four stages:

1. C simulation (`csim_design`)
2. C synthesis (`csynth_design`)
3. C/RTL co-simulation (`cosim_design`)
4. Export RTL IP (`export_design -format ip_catalog`)

Key architectural optimizations applied in HLS:

* **Pinned URAM Weights (`uram_weights`):** All `807,648` INT8 convolutional weights (`Conv2d_0` through `Conv2d_13_pw`) are burst-loaded once (`II = 1`) into 2-port URAM cyclically reshaped by `factor=8` (`dim=1`), delivering 8 weights per clock cycle. Only the final `512 × 1001` classifier (`512,512` weights) streams directly from DDR4.
* **Ping-Pong Activation Staging (`uram_fm_ab` & `bram_fm_tmp`):** Intermediate feature maps alternate across two disjoint URAM buffers reshaped by `factor=4` (`dim=1, latency=2`), eliminating read/write port conflicts and off-chip activation spills.
* **Metadata & Accumulation Tiers:** `bram_biases` (`6,473` INT32 entries) maps to single-port BRAM, `bram_shifts` (`5,472` INT8 entries) maps to LUTRAM, and `sum_buf` / `acc_buf` map to `factor=4` partitioned BRAM for `II = 1` accumulation across `conv3x3`, `dwconv3x3` (`16` MACs/cycle), `conv1x1` (`16` MACs/cycle), `avgpool`, and `fc`.

The output of this step is an exported IP catalog archive containing the synthesized Verilog RTL.

### 2. Vivado

In Vivado, integrate the exported `mobilenet_top_0` IP into your Zynq UltraScale+ MPSoC block design targeting **`xck26-sfvc784-2LV-c`**:

1. Configure the PS programmable logic clock (`pl_clk0`) to **250 MHz** (`4.0 ns` period).
2. Connect the `s_axi_ctrl` interface to `M_AXI_HPM0_FPD` for control/status registers and 64-bit buffer pointers.
3. Connect the four AXI4-Master memory bundles (`m_axi_gmem0` for `image`/`logits`, `m_axi_gmem1` for `fm`, `m_axi_gmem2` for `weights`, and `m_axi_gmem3` for `biases`/`shifts`) to the Zynq HP slave ports (`S_AXI_HP0_FPD` / `S_AXI_HP1_FPD`) via AXI SmartConnect.
4. Run Synthesis, Implementation, and Generate Bitstream.

### 3. Host

After bitstream generation completes, locate the two hardware files from your Vivado project directory:

1. **`design_1_wrapper.bit`** (`<Vivado_Project>/<Project>.runs/impl_1/design_1_wrapper.bit`)
2. **`design_1.hwh`** (`<Vivado_Project>/<Project>.gen/sources_1/bd/design_1/hw_handoff/design_1.hwh`)

Along with the five quantized parameter and test files:

3. **`weights.bin`**, **`biases.bin`**, **`shifts.bin`**, **`image.bin`**, and **`tf_logits.bin`**

Rename `design_1_wrapper.bit` and `design_1.hwh` to matching base names (`mobilenet.bit` and `mobilenet.hwh` — PYNQ requires identical prefixes), copy all seven files to `/home/ubuntu/` on the board via `scp`, and run `python3 /home/ubuntu/run_mobilenet.py`.
