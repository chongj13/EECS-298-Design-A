# MobileNetV1-0.5 FPGA Accelerator

This repository implements an INT8 **MobileNetV1-0.5** inference accelerator on the **AMD Kria K26 SOM (`xck26-sfvc784-2LV-c`)** (KV260 / KR260) at **250 MHz** (`249.998 MHz` measured). By pinning all **807,648 INT8 convolutional weights** across 27 layers in UltraRAM (`URAM288`, cyclically reshaped with `factor=8`) and isolating intermediate feature maps in a ping-pong URAM buffer (`uram_fm_ab` / `bram_fm_tmp`), the accelerator avoids off-chip DDR4 weight reloads and achieves an average inference latency of **111.32 ms (8.98 FPS)** with exact Top-1 parity against TensorFlow.

---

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
