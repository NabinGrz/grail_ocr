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
    final args = _buildArgs(image, includeUsesLanguageCorrection: true);

    try {
      final result = await _channel.invokeListMethod<Map<dynamic, dynamic>>(
        'recognizeText',
        args,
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
    final args = _buildArgs(image, includeUsesLanguageCorrection: false);

    try {
      final result = await _channel.invokeListMethod<String>(
        'detectBarcodes',
        args,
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

  Map<String, Object?> _buildArgs(
    VisionImagePayload image, {
    required bool includeUsesLanguageCorrection,
  }) {
    final yLength = image.width * image.height;
    final grayBytes = image.grayBytes ??
        ((image.nv21Bytes != null && image.nv21Bytes!.length >= yLength)
            ? Uint8List.sublistView(image.nv21Bytes!, 0, yLength)
            : null);

    if (grayBytes != null && grayBytes.isNotEmpty) {
      return <String, Object?>{
        'grayBytes': grayBytes,
        'width': image.width,
        'height': image.height,
        if (includeUsesLanguageCorrection) 'usesLanguageCorrection': false,
      };
    }

    final encoded = image.encodedPngBytes;
    if (encoded != null && encoded.isNotEmpty) {
      return <String, Object?>{
        'imageBytes': encoded,
        if (includeUsesLanguageCorrection) 'usesLanguageCorrection': false,
      };
    }

    throw const ScannerFailure(
      kind: ScannerFailureKind.vision,
      message: 'Apple Vision requires grayscale or encoded image bytes.',
    );
  }

  @override
  Future<void> dispose() async {}
}
