import 'dart:ui' show Size;

import 'package:google_mlkit_barcode_scanning/google_mlkit_barcode_scanning.dart';
import 'package:google_mlkit_text_recognition/google_mlkit_text_recognition.dart';

import '../../domain/entities/ocr_text_block.dart';
import '../../domain/entities/scanner_failure.dart';
import '../../domain/services/on_device_vision_engine.dart';

class MlKitVisionEngine implements OnDeviceVisionEngine {
  MlKitVisionEngine({
    TextRecognizer? textRecognizer,
    BarcodeScanner? barcodeScanner,
  })  : _textRecognizer =
            textRecognizer ?? TextRecognizer(script: TextRecognitionScript.latin),
        _barcodeScanner = barcodeScanner ??
            BarcodeScanner(
              formats: const [
                BarcodeFormat.qrCode,
                BarcodeFormat.code128,
                BarcodeFormat.code39,
              ],
            );

  final TextRecognizer _textRecognizer;
  final BarcodeScanner _barcodeScanner;

  @override
  Future<List<OcrTextBlock>> recognizeText(VisionImagePayload image) async {
    try {
      final recognized = await _textRecognizer.processImage(_toInputImage(image));
      final blocks = <OcrTextBlock>[];
      for (final block in recognized.blocks) {
        for (final line in block.lines) {
          final text = line.text.trim();
          if (text.isEmpty) {
            continue;
          }
          final rect = line.boundingBox;
          blocks.add(
            OcrCoordinateNormalizer.fromPixelBox(
              text: text,
              pixelLeft: rect.left,
              pixelTop: rect.top,
              pixelWidth: rect.width,
              pixelHeight: rect.height,
              imageWidth: image.width,
              imageHeight: image.height,
              confidence: line.confidence,
            ),
          );
        }
      }
      return blocks;
    } catch (error) {
      if (error is ScannerFailure) {
        rethrow;
      }
      throw ScannerFailure(
        kind: ScannerFailureKind.vision,
        message: 'ML Kit text recognition failed: $error',
        cause: error,
      );
    }
  }

  @override
  Future<List<String>> detectBarcodes(VisionImagePayload image) async {
    try {
      final barcodes = await _barcodeScanner.processImage(_toInputImage(image));
      return barcodes
          .map((b) => b.rawValue?.trim() ?? '')
          .where((v) => v.isNotEmpty)
          .toList(growable: false);
    } catch (error) {
      if (error is ScannerFailure) {
        rethrow;
      }
      throw ScannerFailure(
        kind: ScannerFailureKind.vision,
        message: 'ML Kit barcode scanning failed: $error',
        cause: error,
      );
    }
  }

  InputImage _toInputImage(VisionImagePayload image) {
    final nv21 = image.nv21Bytes;
    if (nv21 != null && nv21.isNotEmpty) {
      return InputImage.fromBytes(
        bytes: nv21,
        metadata: InputImageMetadata(
          size: Size(image.width.toDouble(), image.height.toDouble()),
          rotation: InputImageRotation.rotation0deg,
          format: InputImageFormat.nv21,
          bytesPerRow: image.width,
        ),
      );
    }

    final rgba = image.rgbaBytes;
    if (rgba != null && rgba.isNotEmpty) {
      return InputImage.fromBitmap(
        bitmap: rgba,
        width: image.width,
        height: image.height,
      );
    }

    throw const ScannerFailure(
      kind: ScannerFailureKind.vision,
      message: 'ML Kit requires NV21 grayscale or RGBA bytes.',
    );
  }

  @override
  Future<void> dispose() async {
    await Future.wait([
      _textRecognizer.close(),
      _barcodeScanner.close(),
    ]);
  }
}
