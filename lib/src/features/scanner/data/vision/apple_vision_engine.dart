import 'package:flutter/services.dart';

import '../../domain/entities/ocr_text_block.dart';
import '../../domain/entities/scanner_failure.dart';
import '../../domain/services/on_device_vision_engine.dart';

const String kAppleVisionChannelName = 'com.app/apple_vision_scanner';

class AppleVisionEngine implements OnDeviceVisionEngine {
  AppleVisionEngine({MethodChannel? channel})
      : _channel = channel ?? const MethodChannel(kAppleVisionChannelName);

  final MethodChannel _channel;

  @override
  Future<List<OcrTextBlock>> recognizeText(VisionImagePayload image) async {
    final bytes = image.encodedPngBytes;
    if (bytes == null || bytes.isEmpty) {
      throw const ScannerFailure(
        kind: ScannerFailureKind.vision,
        message: 'Apple Vision OCR requires encoded image bytes.',
      );
    }

    try {
      final result = await _channel.invokeListMethod<Map<dynamic, dynamic>>(
        'recognizeText',
        <String, Object?>{
          'imageBytes': bytes,
          'usesLanguageCorrection': false,
        },
      );
      if (result == null) {
        return const [];
      }
      return result
          .map(OcrTextBlock.fromMap)
          .where((block) => block.text.isNotEmpty)
          .toList(growable: false);
    } on PlatformException catch (error) {
      throw ScannerFailure(
        kind: ScannerFailureKind.vision,
        message: 'Apple Vision OCR failed: ${error.message ?? error.code}',
        cause: error,
      );
    }
  }

  @override
  Future<List<String>> detectBarcodes(VisionImagePayload image) async {
    final bytes = image.encodedPngBytes;
    if (bytes == null || bytes.isEmpty) {
      throw const ScannerFailure(
        kind: ScannerFailureKind.vision,
        message: 'Apple Vision barcode detection requires encoded image bytes.',
      );
    }

    try {
      final result = await _channel.invokeListMethod<String>(
        'detectBarcodes',
        <String, Object?>{'imageBytes': bytes},
      );
      return result ?? const [];
    } on PlatformException catch (error) {
      throw ScannerFailure(
        kind: ScannerFailureKind.vision,
        message: 'Apple Vision barcode failed: ${error.message ?? error.code}',
        cause: error,
      );
    }
  }

  @override
  Future<void> dispose() async {}
}
