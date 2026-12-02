import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:grail_ocr/src/features/scanner/data/vision/frame_preprocessor.dart';
import 'package:grail_ocr/src/features/scanner/data/vision/paddle_ctc_decoder.dart';
import 'package:grail_ocr/src/features/scanner/data/vision/paddle_onnx_vision_engine.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/extracted_card_data.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/ocr_text_block.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/scan_mode.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/scanner_debug_metrics.dart';
import 'package:grail_ocr/src/features/scanner/domain/services/card_scan_pipeline.dart';
import 'package:grail_ocr/src/features/scanner/domain/services/on_device_vision_engine.dart';
import 'package:grail_ocr/src/features/scanner/presentation/widgets/debug_metrics_overlay.dart';
import 'package:grail_ocr/src/features/scanner/presentation/widgets/match_confirmation_sheet.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

class _StubVisionEngine implements OnDeviceVisionEngine {
  _StubVisionEngine(this.handler, {this.barcodeHandler});

  final List<OcrTextBlock> Function(int callIndex, VisionImagePayload image)
      handler;
  final List<String> Function(VisionImagePayload image)? barcodeHandler;
  int ocrCallCount = 0;

  @override
  Future<List<OcrTextBlock>> recognizeText(VisionImagePayload image) async {
    final idx = ocrCallCount++;
    return handler(idx, image);
  }

  @override
  Future<List<String>> detectBarcodes(VisionImagePayload image) async =>
      barcodeHandler?.call(image) ?? const [];

  @override
  Future<void> dispose() async {}
}

Uint8List _buildSyntheticJpeg({
  int width = 1080,
  int height = 1920,
  int darkLuma = 40,
  int lightLuma = 180,
  int checkerStep = 8,
}) {
  final bytes = Uint8List(width * height);
  for (var r = 0; r < height; r++) {
    for (var c = 0; c < width; c++) {
      bytes[r * width + c] =
          ((r ~/ checkerStep + c ~/ checkerStep) % 2 == 0)
              ? darkLuma
              : lightLuma;
    }
  }
  final gray = cv.Mat.fromList(height, width, cv.MatType.CV_8UC1, bytes);
  final bgr = cv.cvtColor(gray, cv.COLOR_GRAY2BGR);
  try {
    final (ok, encoded) = cv.imencode('.jpg', bgr);
    if (!ok) {
      throw StateError('Failed to encode synthetic JPEG');
    }
    return encoded;
  } finally {
    bgr.dispose();
    gray.dispose();
  }
}

CapturedPhotoInput _buildInput({
  ScanMode mode = ScanMode.raw,
  bool forcePaddleForBottom = false,
  int darkLuma = 120,
  int lightLuma = 220,
}) {
  return CapturedPhotoInput(
    jpegBytes: _buildSyntheticJpeg(darkLuma: darkLuma, lightLuma: lightLuma),
    previewAspectRatio: 390 / 844,
    normalizedGuide: const NormalizedRect(
      left: 0.11,
      top: 0.17,
      width: 0.78,
      height: 0.50,
    ),
    mode: mode,
    forcePaddleForBottom: forcePaddleForBottom,
  );
}

List<List<double>> _buildProbRowsForSequence({
  required PaddleCtcDecoder decoder,
  required List<int> classIndices,
  double peakProb = 0.92,
}) {
  final numClasses = decoder.numClasses;
  final residual = (1.0 - peakProb) / (numClasses - 1);
  return classIndices.map((target) {
    final row = List<double>.filled(numClasses, residual);
    row[target] = peakProb;
    return row;
  }).toList(growable: false);
}

int _classIndexForChar(PaddleCtcDecoder decoder, String ch) {
  if (ch == ' ') {
    return decoder.tokens.length + 1;
  }
  final idx = decoder.tokens.indexOf(ch);
  expect(idx, isNonNegative, reason: 'Character "$ch" missing in dict.txt');
  return idx + 1;
}

void main() {
  group('PaddleCtcDecoder', () {
    late PaddleCtcDecoder decoder;

    setUpAll(() {
      final dictText =
          File('assets/models/paddle_ocr/dict.txt').readAsStringSync();
      decoder = PaddleCtcDecoder.fromDictContent(
        dictText,
        expectedClassCount: 438,
      );
    });

    test('aligns verified 436 dict tokens + blank(0) + trailing space(437) == 438 classes', () {
      expect(decoder.tokens.length, 436);
      expect(decoder.hasTrailingSpaceToken, isTrue);
      expect(decoder.numClasses, 438);
    });

    test('collapses consecutive duplicates, drops blank 0, and preserves repeats across blanks (108/195 & TG29/TG30)', () {
      // Simulate "100/195" and "108/195" with duplicates and blank=0 separators:
      // 1, 1, 0, 0(dup), 0(blank), 0, 8, /, 1, 9, 9, 5
      final seq108 = [
        _classIndexForChar(decoder, '1'),
        _classIndexForChar(decoder, '1'),
        0,
        _classIndexForChar(decoder, '0'),
        _classIndexForChar(decoder, '0'),
        _classIndexForChar(decoder, '8'),
        _classIndexForChar(decoder, '/'),
        _classIndexForChar(decoder, '1'),
        _classIndexForChar(decoder, '9'),
        _classIndexForChar(decoder, '9'),
        _classIndexForChar(decoder, '5'),
      ];
      final decoded108 = decoder.decodeMatrix(
        _buildProbRowsForSequence(
          decoder: decoder,
          classIndices: seq108,
          peakProb: 0.94,
        ),
      );
      expect(decoded108.text, '108/195');
      expect(decoded108.confidence, closeTo(0.94, 1e-4));

      // Simulate repeated digits across blank: "GG33/TG30" & "TG29/TG30"
      final seqTg = [
        0,
        _classIndexForChar(decoder, 'T'),
        _classIndexForChar(decoder, 'T'),
        _classIndexForChar(decoder, 'G'),
        _classIndexForChar(decoder, '2'),
        _classIndexForChar(decoder, '9'),
        _classIndexForChar(decoder, '/'),
        _classIndexForChar(decoder, 'T'),
        _classIndexForChar(decoder, 'G'),
        _classIndexForChar(decoder, '3'),
        _classIndexForChar(decoder, '0'),
        0,
      ];
      final decodedTg = decoder.decodeMatrix(
        _buildProbRowsForSequence(decoder: decoder, classIndices: seqTg),
      );
      expect(decodedTg.text, 'TG29/TG30');

      // Repeated same char separated by blank 0 -> preserved twice ("11")
      final seqRepeatAcrossBlank = [
        _classIndexForChar(decoder, '1'),
        0,
        _classIndexForChar(decoder, '1'),
        _classIndexForChar(decoder, ' '),
        _classIndexForChar(decoder, '0'),
        0,
        _classIndexForChar(decoder, '0'),
      ];
      final decodedRepeat = decoder.decodeMatrix(
        _buildProbRowsForSequence(
          decoder: decoder,
          classIndices: seqRepeatAcrossBlank,
        ),
      );
      expect(decodedRepeat.text, '11 00');
    });

    test('computes softmax confidence when passed raw unnormalized logits', () {
      final tIdx = _classIndexForChar(decoder, 'T');
      final gIdx = _classIndexForChar(decoder, 'G');
      final row0 = List<double>.filled(decoder.numClasses, 0.0)..[tIdx] = 8.0;
      final row1 = List<double>.filled(decoder.numClasses, 0.0)..[gIdx] = 8.0;
      final decoded = decoder.decodeMatrix([row0, row1]);
      expect(decoded.text, 'TG');
      expect(decoded.confidence, greaterThan(0.85));
      expect(decoded.confidence, lessThanOrEqualTo(1.0));
    });
  });

  group('PaddleOnnxVisionEngine Preprocessing & Box Extraction', () {
    test('prepares det NCHW tensor <= 480px padded to multiples of 32 and rec tensor height 48', () {
      final bgr = cv.Mat.create(rows: 300, cols: 600, r: 255, g: 255, b: 255);
      final rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB);
      try {
        final detPrep = PaddleOnnxVisionEngine.prepareDetInput(rgb);
        expect(detPrep.resizedWidth, 480);
        expect(detPrep.resizedHeight, 240);
        expect(detPrep.paddedWidth % 32, 0);
        expect(detPrep.paddedHeight % 32, 0);
        expect(
          detPrep.tensorData.length,
          3 * detPrep.paddedWidth * detPrep.paddedHeight,
        );

        final recPrep = PaddleOnnxVisionEngine.prepareRecInput(rgb);
        expect(recPrep.height, 48);
        expect(recPrep.width, 96);
        expect(recPrep.tensorData.length, 3 * 48 * 96);
        // Pure white (255) -> (1.0 - 0.5) / 0.5 = +1.0
        expect(recPrep.tensorData.first, closeTo(1.0, 1e-4));
      } finally {
        rgb.dispose();
        bgr.dispose();
      }
    });

    test('thresholds probMap at 0.30, drops tiny noise, expands boxes, and sorts top-to-bottom left-to-right', () {
      const w = 160;
      const h = 96;
      final probMap = List<double>.filled(w * h, 0.0);

      void fillRect(int x0, int y0, int bw, int bh, double val) {
        for (var y = y0; y < y0 + bh; y++) {
          for (var x = x0; x < x0 + bw; x++) {
            probMap[y * w + x] = val;
          }
        }
      }

      // Noise speck (4x4 < 8x6) -> dropped
      fillRect(5, 5, 4, 4, 0.95);
      // Below threshold (0.25 < 0.30) -> dropped
      fillRect(10, 60, 40, 14, 0.25);
      // Valid bottom box and valid top box (inserted out of order to test sorting)
      fillRect(20, 50, 50, 16, 0.85);
      fillRect(15, 12, 40, 14, 0.80);

      final boxes = PaddleOnnxVisionEngine.extractDetBoxesFromProbMap(
        probMap: probMap,
        mapWidth: w,
        mapHeight: h,
        activeWidth: w,
        activeHeight: h,
        scale: 1.0,
        roiWidth: w,
        roiHeight: h,
      );

      expect(boxes.length, 2);
      expect(boxes[0].top, lessThan(boxes[1].top));
      // Expanded (+12% W, +22% H)
      expect(boxes[0].width, greaterThan(40));
      expect(boxes[0].height, greaterThan(14));
      expect(boxes[1].width, greaterThan(50));
      expect(boxes[1].height, greaterThan(16));
    });
  });

  group('CardScanPipeline PaddleOCR Fallback & A/B Toggle', () {
    test('skips PaddleOCR when ML Kit succeeds on Raw collectorNumber', () async {
      final mlkit = _StubVisionEngine((callIdx, _) {
        if (callIdx == 0) {
          return const [
            OcrTextBlock(
              text: 'Charizard ex',
              left: 0.1,
              top: 0.2,
              width: 0.4,
              height: 0.4,
            ),
          ];
        }
        return const [
          OcrTextBlock(
            text: 'G OBF EN 125/197',
            left: 0.1,
            top: 0.3,
            width: 0.5,
            height: 0.3,
          ),
        ];
      });
      final paddle = _StubVisionEngine((_, _) => const []);

      final pipeline = CardScanPipeline(
        preprocessor: const FramePreprocessor(),
        visionEngine: mlkit,
        paddleVisionEngine: paddle,
      );

      final outcome = await pipeline.processCapturedPhoto(_buildInput());
      expect(paddle.ocrCallCount, 0);
      expect(outcome.extractedData.extracted.collectorNumber.value, '125/197');
      expect(
        outcome.extractedData.extracted.collectorNumber.source,
        'ocr_raw',
      );
      expect(outcome.extractedData.captureMetrics.paddleOcrMs, 0);
    });

    test('triggers PaddleOCR fallback when ML Kit misses and rescues dark hollow TG29/TG30 with paddle_onnx source', () async {
      final mlkit = _StubVisionEngine((callIdx, _) {
        if (callIdx == 0) {
          return const [
            OcrTextBlock(
              text: 'Pikachu VMAX',
              left: 0.1,
              top: 0.2,
              width: 0.4,
              height: 0.4,
            ),
          ];
        }
        return const [
          OcrTextBlock(
            text: 'NOISE',
            left: 0.1,
            top: 0.3,
            width: 0.2,
            height: 0.2,
          ),
        ];
      });

      final paddle = _StubVisionEngine((callIdx, _) {
        // Dark corner (<115): call 0 = bottomLeft(raw), call 1 = bottomLeft(hollow_erode)
        if (callIdx == 0) {
          return const [];
        }
        return const [
          OcrTextBlock(
            text: 'E LOR TG29/TG30',
            left: 0.05,
            top: 0.2,
            width: 0.6,
            height: 0.4,
          ),
        ];
      });

      final pipeline = CardScanPipeline(
        preprocessor: const FramePreprocessor(),
        visionEngine: mlkit,
        paddleVisionEngine: paddle,
      );

      final outcome = await pipeline.processCapturedPhoto(
        _buildInput(darkLuma: 20, lightLuma: 100),
      );

      expect(paddle.ocrCallCount, 2);
      expect(
        outcome.extractedData.extracted.collectorNumber.value,
        'TG29/TG30',
      );
      expect(
        outcome.extractedData.extracted.collectorNumber.source,
        'paddle_onnx',
      );
      expect(outcome.extractedData.extracted.setCode.value, 'LOR');
      expect(outcome.extractedData.extracted.setCode.source, 'paddle_onnx');
      expect(outcome.extractedData.extracted.regulationMark.value, 'E');
      expect(
        outcome.extractedData.extracted.regulationMark.source,
        'paddle_onnx',
      );
      expect(outcome.extractedData.readyForValidation, isTrue);

      final json = outcome.extractedData.toJson();
      final metricsJson = json['captureMetrics']! as Map<String, Object?>;
      expect(metricsJson.containsKey('paddleOcrMs'), isTrue);
      expect(metricsJson['paddleOcrMs'], isA<int>());
    });

    test('falls back to bottomRightCorner when bottomLeftCorner yields no number, rescuing 108/195', () async {
      final mlkit = _StubVisionEngine((callIdx, _) {
        if (callIdx == 0) {
          return const [
            OcrTextBlock(
              text: 'Lugia V',
              left: 0.1,
              top: 0.2,
              width: 0.4,
              height: 0.4,
            ),
          ];
        }
        return const [];
      });

      final paddle = _StubVisionEngine((callIdx, _) {
        // Bright corner (>=115): call 0 = bottomLeft(raw), call 1 = bottomRight(raw)
        if (callIdx == 0) {
          return const [];
        }
        return const [
          OcrTextBlock(
            text: 'F SIT EN 108/195',
            left: 0.05,
            top: 0.2,
            width: 0.6,
            height: 0.4,
          ),
        ];
      });

      final pipeline = CardScanPipeline(
        preprocessor: const FramePreprocessor(),
        visionEngine: mlkit,
        paddleVisionEngine: paddle,
      );

      final outcome = await pipeline.processCapturedPhoto(_buildInput());
      expect(paddle.ocrCallCount, 2);
      expect(outcome.extractedData.extracted.collectorNumber.value, '108/195');
      expect(
        outcome.extractedData.extracted.collectorNumber.source,
        'paddle_onnx',
      );
      expect(outcome.debugMetrics.activeBottomPass, 'paddle_bottomRight(raw)');
    });

    test('runs PaddleOCR when forcePaddleForBottom is true even if ML Kit succeeded', () async {
      final mlkit = _StubVisionEngine((callIdx, _) {
        if (callIdx == 0) {
          return const [
            OcrTextBlock(
              text: 'Charizard ex',
              left: 0.1,
              top: 0.2,
              width: 0.4,
              height: 0.4,
            ),
          ];
        }
        return const [
          OcrTextBlock(
            text: 'G OBF EN 125/197',
            left: 0.1,
            top: 0.3,
            width: 0.5,
            height: 0.3,
          ),
        ];
      });

      final paddle = _StubVisionEngine((_, _) {
        return const [
          OcrTextBlock(
            text: 'G OBF EN 125/197',
            left: 0.1,
            top: 0.3,
            width: 0.5,
            height: 0.3,
          ),
        ];
      });

      final pipeline = CardScanPipeline(
        preprocessor: const FramePreprocessor(),
        visionEngine: mlkit,
        paddleVisionEngine: paddle,
      );

      final outcome = await pipeline.processCapturedPhoto(
        _buildInput(forcePaddleForBottom: true),
      );
      expect(paddle.ocrCallCount, 1);
      expect(
        outcome.extractedData.extracted.collectorNumber.source,
        'paddle_onnx',
      );
    });

    test('Graded mode preserves barcode certNumber priority while PaddleOCR rescues missing slab fields', () async {
      final mlkit = _StubVisionEngine(
        (_, _) => const [
          // ML Kit only sees grader, misses grade and cardName
          OcrTextBlock(
            text: 'PSA',
            left: 0.72,
            top: 0.08,
            width: 0.20,
            height: 0.14,
          ),
        ],
        barcodeHandler: (_) => const ['84210945'],
      );

      final paddle = _StubVisionEngine((_, _) {
        return const [
          OcrTextBlock(
            text: 'PSA',
            left: 0.72,
            top: 0.08,
            width: 0.20,
            height: 0.14,
          ),
          OcrTextBlock(
            text: '2023 POKEMON OBF EN',
            left: 0.05,
            top: 0.10,
            width: 0.56,
            height: 0.14,
          ),
          OcrTextBlock(
            text: 'CHARIZARD EX',
            left: 0.05,
            top: 0.30,
            width: 0.50,
            height: 0.16,
          ),
          OcrTextBlock(
            text: 'GEM MT 10',
            left: 0.68,
            top: 0.42,
            width: 0.28,
            height: 0.20,
          ),
          OcrTextBlock(
            text: '99999999',
            left: 0.68,
            top: 0.72,
            width: 0.26,
            height: 0.14,
          ),
        ];
      });

      final pipeline = CardScanPipeline(
        preprocessor: const FramePreprocessor(),
        visionEngine: mlkit,
        paddleVisionEngine: paddle,
      );

      final outcome = await pipeline.processCapturedPhoto(
        _buildInput(mode: ScanMode.graded),
      );

      expect(paddle.ocrCallCount, 1);
      expect(outcome.extractedData.graded?.grader.value, 'PSA');
      expect(outcome.extractedData.graded?.grader.source, 'ocr_raw');
      expect(outcome.extractedData.graded?.grade.value, 'GEM MT 10');
      expect(outcome.extractedData.graded?.grade.source, 'paddle_onnx');
      expect(outcome.extractedData.extracted.cardName.value, 'CHARIZARD EX');
      expect(outcome.extractedData.extracted.cardName.source, 'paddle_onnx');
      // Barcode certNumber priority must be preserved over OCR certNumber
      expect(outcome.extractedData.graded?.certNumber.value, '84210945');
      expect(outcome.extractedData.graded?.certNumber.source, 'barcode');
      expect(outcome.extractedData.graded?.certFromBarcode, isTrue);
      expect(outcome.extractedData.readyForValidation, isTrue);
    });
  });

  group('DebugMetricsOverlay & MatchConfirmationSheet Paddle UI', () {
    testWidgets('DebugMetricsOverlay renders Force PaddleOCR chip and paddleMs readout', (
      tester,
    ) async {
      var toggled = false;
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: DebugMetricsOverlay(
              metrics: const ScannerDebugMetrics(
                sharpnessScore: 110.0,
                glareRatio: 0.02,
                prepMs: 14,
                ocrMs: 32,
                paddleOcrMs: 67,
                ocrPasses: 3,
                totalMs: 113,
              ),
              forcePaddleForBottom: true,
              onSaveDebugRois: () {},
              onToggleForcePaddle: () => toggled = true,
            ),
          ),
        ),
      );

      expect(find.text('Force PaddleOCR'), findsOneWidget);
      expect(find.text('paddleMs: 67ms'), findsOneWidget);

      await tester.tap(find.text('Force PaddleOCR'));
      expect(toggled, isTrue);
    });

    testWidgets('MatchConfirmationSheet displays Local AI badge on paddle_onnx fields', (
      tester,
    ) async {
      const data = ExtractedCardData(
        mode: ScanMode.raw,
        readyForValidation: true,
        captureMetrics: CaptureMetrics(
          sharpnessScore: 120.0,
          glareRatio: 0.01,
          prepMs: 15,
          ocrMs: 40,
          paddleOcrMs: 55,
          totalMs: 110,
          ocrPassesUsed: 3,
        ),
        extracted: ExtractedFieldsPayload(
          cardName: ExtractedField<String>(
            value: 'Pikachu VMAX',
            source: 'ocr_raw',
          ),
          collectorNumber: ExtractedField<String>(
            value: 'TG29/TG30',
            source: 'paddle_onnx',
          ),
          setCode: ExtractedField<String>(
            value: 'LOR',
            source: 'paddle_onnx',
          ),
        ),
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: MatchConfirmationSheet(
              data: data,
              selectedFinish: CardFinish.normal,
              onSelectFinish: (_) {},
              onRetake: () {},
              onConfirm: (_) {},
            ),
          ),
        ),
      );

      expect(find.text('Local AI'), findsNWidgets(2));
    });
  });
}
