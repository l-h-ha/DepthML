# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-01

- Add `Embedding`, `LayerNorm`, and `MultiheadAttention`.
- Add `RNN`, `GRU`, and `LSTM`.
- Add `model.to(device)` and `no_grad()`. Require DepthTensor 3.0.1.
- Add dataset loading and padding masks for variable-length batches.
- Add accuracy, MAE, and MSE metrics.
- Add step and cosine learning-rate schedules.
- Add cross-entropy for integer labels and skip padding with `ignore_index`.
- Add `train()`, `eval()`, `named_modules()`, and `named_buffers()`.
- Add AdamW and optimizer parameter groups. Save scheduler progress in checkpoints.
- Add `TransformerEncoderLayer` and compare its outputs, gradients, and AdamW updates with PyTorch.
- Skip NaN and infinite padding in attention and Transformer layers.
- Check group order before scheduling and restore saved learning rates from checkpoints.
- Fix AdamW decay with float16 settings and reject invalid Adam beta values.
- Fix buffer and parameter replacement. Skip repeated containers when walking modules.
- Add Transformer text and GRU forecasting examples.
- Save and load built-in model architecture and weights together.
- Export feed-forward models to ONNX and check predictions with ONNX Runtime.
- Add Xavier aliases for Glorot and He aliases for Kaiming initializers.

- Use DepthTensor 3.x, `device="cuda"`, and `loss.backward()`. Build lowercase wheels from both source directory spellings.
- Pass the model's training mode and device to nested Sequential models. Skip frozen parameters and count shared parameters once.
- Fix layer gradients, noncontiguous inputs, CUDA Dropout, BatchNormalization state updates, and initializer dtype and device handling.
- Fix activation and loss gradients, loss reduction shapes, and softmax cross-entropy for large logits.
- Accept named and bare tensors in optimizers. Fix Adam bias correction for missing gradients, mixed-device updates, and float16 gradient clipping.
- Update the MNIST examples, add a CPU training benchmark, and test the wheel before PyPI upload.
- Keep existing weights when building Sequential slices or adding layers. Use each call's training mode for shared layers.
- Skip cycles when collecting parameters.
- Skip frozen parameters in optimizer updates and gradient clipping. Clear stale gradients in `zero_grad()`.
- Fix overflow in SGD, Adam, and RMSprop updates. Leave gradients unchanged when their norm is within the limit.
- Accept integer and Boolean inputs in CUDA convolution and max pooling.
- Fix Dropout for dropped infinities and large float16 scales. Avoid intermediate overflow in BatchNormalization statistics.
- Fix integer MSE, float16 cross-entropy clipping, and softmax cross-entropy with masked logits.
- Restore layer attributes after a failed Sequential build. Keep a parent unbuilt until it checks changes to nested layers.
- Find parameters in tuples and call each custom `parameters()` method once.
- Reset optimizer buffers when a parameter changes shape, dtype, or device. Update and clip each tensor once.
- Keep the wider dtype when adding Conv2d bias. Avoid overflow in global average pooling. Return zero for GELU at negative infinity.
- Find trainable parameters in dictionaries.
- Pass Sequential's training mode to layers inside custom blocks.
- Save and load model and optimizer checkpoints.
- Add a batch iterator with shuffling and device placement.
- Add `model.evaluate()` for loss in evaluation mode.
- Save custom weights and skip cached inputs in checkpoints. Reject conflicting writes to shared storage.
- Keep NumPy optimizer settings in their saved dtype.
- Match flat regression targets by sample. Keep reductions for wrapped built-in losses.
- Check the batch device even when no batches are returned.
- Match flat targets in wrapped MSE during evaluation.
- Reject conflicting checkpoint writes within a single tensor.
- Keep cached inputs out of checkpoints after rebuilding or collecting custom parameters. Add `register_parameter()` for new weights.
- Reject reserved buffer names before changing model state.
- Keep checkpoint keys stable when weights or buffers have aliases.
- Allow registration on class placeholders and slots.
- Keep evaluation mode active in loss callbacks. Reject unequal batch lengths.
- Skip stale optimizer buffers when a weight is replaced.

## [0.2.0] - 2026-01-11
