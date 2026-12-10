# MobileNetV1 FPGA Accelerator (Design A)

This repository implements a low-latency INT8 **MobileNetV1** inference accelerator on the **AMD Kria K26 (`xck26-sfvc784-2LV-c`)** using a hybrid URAM/BRAM/LUTRAM memory hierarchy and `II=1` pipelined HLS compute kernels [0.1.15].

---

# FPGA

## Platform

AMD Kria K26 SOM (KV260 / KR260), PYNQ Linux (`ubuntu@192.168.10.2`)

## Software prerequisites

AMD Vitis HLS & Vivado Design Suite

## Directly run the demo on the FPGA

This example lets you run our prebuilt **250 MHz** bitstream and quantized weights directly on the Kria board using the files in `./Deploy/`. The host script (`run_mobilenet.py`) runs on the embedded ARM processor: it allocates off-chip memory buffers, loads the quantized weights, biases, shifts, and input image, downloads the bitstream (`mobilenet.bit`) to configure the FPGA logic, runs inference, and checks the output logits against `tf_logits.bin`.

### 1. Transfer files to the board

From your host terminal, copy the bitstream, hardware handoff file, binaries, and host script from `./Deploy/` to the Kria board:

```bash
scp ./Deploy/design_1_wrapper.bit ubuntu@192.168.10.2:~/mobilenet.bit
scp ./Deploy/design_1.hwh ubuntu@192.168.10.2:~/mobilenet.hwh
scp ./Deploy/image.bin ./Deploy/weights.bin ./Deploy/shifts.bin ./Deploy/biases.bin ./Deploy/tf_logits.bin ./Deploy/run_mobilenet.py ubuntu@192.168.10.2:/home/ubuntu/

```

### 2. Run the demo

Connect to the board (`ubuntu@192.168.10.2`) via SSH or PuTTY and run:

```bash
python3 /home/ubuntu/run_mobilenet.py
```

You should see output confirming memory allocation, overlay loading, inference execution latency (`~111.32 ms` / `8.98 FPS`), and Top-1 classification parity (`Class 505`) with `tf_logits.bin`.

---

## Build the bitstream and weights from scratch

Our MobileNetV1-0.5 FPGA accelerator is written in C++ for Vitis HLS. Deploying from source follows three steps:

1. **Vitis HLS:** Synthesize the C++ code in `./HLS/` into RTL (Verilog) and export it as an HLS IP core.
2. **Vivado:** Integrate the exported HLS IP into a Zynq UltraScale+ block design at **250 MHz** to generate the bitstream (`.bit`) and hardware handoff file (`.hwh`).
3. **Host:** Upload the `.bit`, `.hwh`, and `.bin` files to the Kria board and run `run_mobilenet.py` on the embedded ARM core via PYNQ.

### 1. Vitis HLS

The C++ source files (`mobilenet.h`, `mobilenet_top.cpp`, `mobilenet_kernels.cpp`) are located in `./HLS/`. There are four standard steps in Vitis HLS:

1. C simulation (`csim_design`)
2. C synthesis (`csynth_design`)
3. C/RTL co-simulation (`cosim_design`)
4. Export RTL IP (`export_design -format ip_catalog`)

Target the Kria K26 part **`xck26-sfvc784-2LV-c`** with a **250 MHz** (`4.0 ns`) clock period and set `mobilenet_top` as the top-level function. The output of this step is an exported HLS IP written in Verilog.

### 2. Vivado

In Vivado, integrate the exported HLS IP (`mobilenet_top_0`) into the Zynq UltraScale+ MPSoC system:

1. Set the programmable logic clock (`pl_clk0`) to **250 MHz**.
2. Connect the AXI4-Lite control port (`s_axi_ctrl`) to the Zynq PS master port (`M_AXI_HPM0_FPD`).
3. Connect the AXI4-Master memory ports (`m_axi_gmem0`–`m_axi_gmem3`) to the Zynq HP slave ports (`S_AXI_HP0_FPD` / `S_AXI_HP1_FPD`) via AXI SmartConnect.
4. Run Synthesis, Implementation, and Bitstream Generation.

### 3. Host

After generating the bitstream, locate the two hardware files from your Vivado project:

1. **`design_1_wrapper.bit`** (`<Vivado_Project>/<Project>.runs/impl_1/`)
2. **`design_1.hwh`** (`<Vivado_Project>/<Project>.gen/sources_1/bd/design_1/hw_handoff/`)

Along with your quantized `.bin` files (`weights.bin`, `biases.bin`, `shifts.bin`, `image.bin`, `tf_logits.bin`) and `run_mobilenet.py`. Rename the `.bit` and `.hwh` files to matching names (`mobilenet.bit` and `mobilenet.hwh`), upload them to `/home/ubuntu/` on the board, and run `python3 /home/ubuntu/run_mobilenet.py`.

### 4. Previous Demo

Uploading Bitstream (.bit) and Hardware Description (.hwh) to AMD Kria K26 SOM (KV260 / KR260), PYNQ Linux (`ubuntu@192.168.10.2`)
<img width="1288" height="389" alt="Uploading Bitstream Hardware Files" src="https://github.com/user-attachments/assets/b6837034-69a4-43f5-bbbd-95560873f33c" />

Uploading Image file and Weights .bin file
<img width="1312" height="193" alt="Uploading Weights Biases" src="https://github.com/user-attachments/assets/bec62023-0bc3-4535-a4fc-166857221a2c" />

K26 SOM Board Run on PuTTY
<img width="515" height="148" alt="Results Kria KR260" src="https://github.com/user-attachments/assets/1adaeb21-8ee8-4a6b-bcea-463f3ddcebb3" />

Picture of Highlight Demo
<img width="3840" height="5120" alt="Demo Highlight" src="https://github.com/user-attachments/assets/a7be92ad-11bd-45fe-b288-fe76367de863" />


