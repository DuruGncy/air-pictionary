# Day 6: ONNX export + int8 quantization (cnn_28_normal.pt)

onnxruntime 1.31.1, onnx 1.23.2, torch 2.15.0+cpu; opset 17, legacy TorchScript exporter. Static int8: QDQ, per-channel int8 weights (reduce_range: 7-bit, avoids u8s8 saturation on AVX2 CPUs without VNNI), uint8 activations, MinMax calibration on 500 stratified Quick, Draw! TRAIN images (seed 0). Air set: report only, never used for calibration.

| variant | size (KB) | max abs logit diff vs torch (QD / air) | QD test top-1 (n=30000) | QD agree w/ torch | air test top-1 (n=90) | air agree w/ torch |
|---|---|---|---|---|---|---|
| torch (.pt) | 509.0 (state dict 506.4) | 0.00e+00 / 0.00e+00 | 86.06% | 100.00% | 85.56% | 100.00% |
| onnx fp32 | 499.8 | 6.68e-06 / 4.77e-06 | 86.06% | 100.00% | 85.56% | 100.00% |
| onnx int8 dynamic | 134.5 | 1.63e-01 / 1.01e-01 | 86.03% | 99.76% | 85.56% | 100.00% |
| onnx int8 static QDQ | 140.0 | 6.10e-01 / 2.40e-01 | 86.04% | 99.27% | 85.56% | 100.00% |

Ops per graph (what got quantized):

- onnx fp32: AveragePool:1 Conv:3 Flatten:1 Gemm:1 MaxPool:3 Relu:3
- onnx int8 dynamic: Add:4 AveragePool:1 Cast:4 ConvInteger:3 DynamicQuantizeLinear:4 Flatten:1 MatMulInteger:1 MaxPool:3 Mul:8 Relu:3 Reshape:3
- onnx int8 static QDQ: AveragePool:1 Conv:3 DequantizeLinear:18 Flatten:1 Gemm:1 MaxPool:3 QuantizeLinear:10
