import 'dart:io';

import 'package:google_mlkit_barcode_scanning/google_mlkit_barcode_scanning.dart';
import 'package:google_mlkit_text_recognition/google_mlkit_text_recognition.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

import '../../domain/entities/ocr_text_block.dart';
import '../../domain/entities/scanner_failure.dart';
import '../../domain/services/on_device_vision_engine.dart';

class MlKitVisionEngine implements OnDeviceVisionEngine {
  MlKitVisionEngine({
    TextRecognizer? textRecognizer,
    BarcodeScanner? barcodeScanner,
    Future<Directory> Function()? tempDirectoryProvider,
  })  : _textRecognizer =
            textRecognizer ?? TextRecognizer(script: TextRecognitionScript.latin),
        _barcodeScanner = barcodeScanner ??
            BarcodeScanner(
              formats: const [
                BarcodeFormat.qrCode,
                BarcodeFormat.code128,
                BarcodeFormat.code39,
              ],
            ),
        _tempDirectoryProvider = tempDirectoryProvider ?? getTemporaryDirectory;

  final TextRecognizer _textRecognizer;
  final BarcodeScanner _barcodeScanner;
  final Future<Directory> Function() _tempDirectoryProvider;

  Directory? _cachedTempDir;
  int _nextFileId = 0;

  @override
  Future<List<OcrTextBlock>> recognizeText(VisionImagePayload image) async {
    try {
      return await _withInputImage(image, (inputImage) async {
        final recognized = await _textRecognizer.processImage(inputImage);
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
      });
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
      return await _withInputImage(image, (inputImage) async {
        final barcodes = await _barcodeScanner.processImage(inputImage);
        return barcodes
            .map((b) => b.rawValue?.trim() ?? '')
            .where((v) => v.isNotEmpty)
            .toList(growable: false);
      });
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

  Future<T> _withInputImage<T>(
    VisionImagePayload image,
    Future<T> Function(InputImage inputImage) action,
  ) async {
    final pngBytes = image.encodedPngBytes;
    if (pngBytes != null && pngBytes.isNotEmpty) {
      final tempDir = _cachedTempDir ??= await _tempDirectoryProvider();
      final fileId = _nextFileId++;
      final tempFile = File(
        p.join(
          tempDir.path,
          'mlkit_roi_${DateTime.now().microsecondsSinceEpoch}_$fileId.png',
        ),
      );
      await tempFile.writeAsBytes(pngBytes, flush: true);
      try {
        return await action(InputImage.fromFilePath(tempFile.path));
      } finally {
        if (await tempFile.exists()) {
          await tempFile.delete();
        }
      }
    }

    final rgba = image.rgbaBytes;
    if (rgba != null && rgba.isNotEmpty) {
      return action(
        InputImage.fromBitmap(
          bitmap: rgba,
          width: image.width,
          height: image.height,
        ),
      );
    }

    throw const ScannerFailure(
      kind: ScannerFailureKind.vision,
      message: 'ML Kit requires encoded PNG or RGBA bytes.',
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
