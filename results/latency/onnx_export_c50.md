# Day 6: ONNX export + int8 quantization (cnn_28_aug_c50.pt)

onnxruntime 1.31.1, onnx 1.23.2, torch 2.15.0+cpu; opset 17, legacy TorchScript exporter. Static int8: QDQ, per-channel int8 weights (reduce_range: 7-bit, avoids u8s8 saturation on AVX2 CPUs without VNNI), uint8 activations, MinMax calibration on 500 stratified Quick, Draw! TRAIN images (seed 0). Air set: report only, never used for calibration.

| variant | size (KB) | max abs logit diff vs torch (QD / air) | QD test top-1 (n=50000) | QD agree w/ torch | air test top-1 (n=90) | air agree w/ torch |
|---|---|---|---|---|---|---|
| torch (.pt) | 599.2 (state dict 596.5) | 0.00e+00 / 0.00e+00 | 91.88% | 100.00% | 90.00% | 100.00% |
| onnx fp32 | 589.9 | 1.14e-05 / 7.63e-06 | 91.88% | 100.00% | 90.00% | 100.00% |
| onnx int8 dynamic | 157.1 | 5.17e-01 / 3.56e-01 | 91.87% | 99.74% | 90.00% | 98.89% |
| onnx int8 static QDQ | 162.9 | 4.01e+00 / 3.73e-01 | 91.90% | 99.31% | 90.00% | 100.00% |

Ops per graph (what got quantized):

- onnx fp32: AveragePool:1 Conv:3 Flatten:1 Gemm:1 MaxPool:3 Relu:3
- onnx int8 dynamic: Add:4 AveragePool:1 Cast:4 ConvInteger:3 DynamicQuantizeLinear:4 Flatten:1 MatMulInteger:1 MaxPool:3 Mul:8 Relu:3 Reshape:3
- onnx int8 static QDQ: AveragePool:1 Conv:3 DequantizeLinear:18 Flatten:1 Gemm:1 MaxPool:3 QuantizeLinear:10
