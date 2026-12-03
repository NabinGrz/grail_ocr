import 'dart:typed_data';

import '../entities/ocr_text_block.dart';

class VisionImagePayload {
  const VisionImagePayload({
    required this.width,
    required this.height,
    this.nv21Bytes,
    this.grayBytes,
    this.rgbaBytes,
    this.encodedPngBytes,
  });

  final int width;
  final int height;
  final Uint8List? nv21Bytes;
  final Uint8List? grayBytes;
  final Uint8List? rgbaBytes;
  final Uint8List? encodedPngBytes;
}

abstract interface class OnDeviceVisionEngine {
  Future<List<OcrTextBlock>> recognizeText(VisionImagePayload image);

  Future<List<String>> detectBarcodes(VisionImagePayload image);

  Future<void> dispose();
}
