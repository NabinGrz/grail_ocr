import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart' show Size;
import 'package:flutter_test/flutter_test.dart';
import 'package:grail_ocr/src/core/utils/card_text_normalizer.dart';
import 'package:grail_ocr/src/features/scanner/data/vision/frame_preprocessor.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/extracted_card_data.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/ocr_text_block.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/scan_mode.dart';
import 'package:grail_ocr/src/features/scanner/domain/parsers/collector_number_parser.dart';
import 'package:grail_ocr/src/features/scanner/domain/parsers/hp_parser.dart';
import 'package:grail_ocr/src/features/scanner/domain/parsers/slab_label_parser.dart';
import 'package:grail_ocr/src/features/scanner/domain/parsers/top_strip_parser.dart';
import 'package:grail_ocr/src/features/scanner/domain/services/card_scan_pipeline.dart';
import 'package:grail_ocr/src/features/scanner/domain/services/on_device_vision_engine.dart';
import 'package:grail_ocr/src/features/scanner/presentation/bloc/scanner_cubit.dart';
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
  bool flatBlur = false,
}) {
  final bytes = Uint8List(width * height);
  if (flatBlur) {
    bytes.fillRange(0, bytes.length, darkLuma);
  } else {
    for (var r = 0; r < height; r++) {
      for (var c = 0; c < width; c++) {
        bytes[r * width + c] =
            ((r ~/ checkerStep + c ~/ checkerStep) % 2 == 0)
                ? darkLuma
                : lightLuma;
      }
    }
  }
  final gray = cv.Mat.fromList(height, width, cv.MatType.CV_8UC1, bytes);
  final bgr = cv.cvtColor(gray, cv.COLOR_GRAY2BGR);
  try {
    final (ok, encoded) = cv.imencode('.jpg', bgr);
    if (!ok) {
      throw StateError('Failed to encode synthetic test JPEG');
    }
    return encoded;
  } finally {
    bgr.dispose();
    gray.dispose();
  }
}

Uint8List _buildAsymmetricDarkLeftBrightRightJpeg({
  int width = 1080,
  int height = 1920,
}) {
  final bytes = Uint8List(width * height);
  for (var r = 0; r < height; r++) {
    for (var c = 0; c < width; c++) {
      // Left half has dark background (~40) so bottomLeft corner mean < 115;
      // right half has bright VMAX rule box (~220) so wide bottomStrip >= 115.
      final checker = ((r ~/ 6 + c ~/ 6) % 2 == 0) ? 0 : 25;
      bytes[r * width + c] = c < width ~/ 2 ? (25 + checker) : (210 + checker);
    }
  }
  final gray = cv.Mat.fromList(height, width, cv.MatType.CV_8UC1, bytes);
  final bgr = cv.cvtColor(gray, cv.COLOR_GRAY2BGR);
  try {
    final (ok, encoded) = cv.imencode('.jpg', bgr);
    if (!ok) {
      throw StateError('Failed to encode asymmetric JPEG');
    }
    return encoded;
  } finally {
    bgr.dispose();
    gray.dispose();
  }
}

Uint8List _buildSyntheticCardInSceneJpeg({
  int width = 1080,
  int height = 1920,
}) {
  // Uniform dark table (25) with a bright sharp-bordered 2.5:3.5 card centered inside the guide.
  final bytes = Uint8List(width * height)..fillRange(0, width * height, 25);
  final cardLeft = (width * 0.22).round();
  final cardRight = (width * 0.80).round();
  final cardTop = (height * 0.22).round();
  final cardBottom = (height * 0.68).round();

  for (var r = cardTop; r < cardBottom; r++) {
    for (var c = cardLeft; c < cardRight; c++) {
      final isBorder =
          r < cardTop + 12 || r >= cardBottom - 12 || c < cardLeft + 12 || c >= cardRight - 12;
      final texture = ((r ~/ 6 + c ~/ 6) % 2 == 0) ? 180 : 210;
      bytes[r * width + c] = isBorder ? 240 : texture;
    }
  }

  final gray = cv.Mat.fromList(height, width, cv.MatType.CV_8UC1, bytes);
  final bgr = cv.cvtColor(gray, cv.COLOR_GRAY2BGR);
  try {
    final (ok, encoded) = cv.imencode('.jpg', bgr);
    if (!ok) {
      throw StateError('Failed to encode card scene JPEG');
    }
    return encoded;
  } finally {
    bgr.dispose();
    gray.dispose();
  }
}

CapturedPhotoInput _buildCapturedPhotoInput({
  Uint8List? jpegBytes,
  String? photoPath,
  String? outputDirectoryPath,
  ScanMode mode = ScanMode.raw,
  double previewAspectRatio = 390 / 844,
  int darkLuma = 40,
  int lightLuma = 180,
  int checkerStep = 8,
  bool flatBlur = false,
}) {
  return CapturedPhotoInput(
    photoPath: photoPath,
    jpegBytes: photoPath == null
        ? (jpegBytes ??
            _buildSyntheticJpeg(
              darkLuma: darkLuma,
              lightLuma: lightLuma,
              checkerStep: checkerStep,
              flatBlur: flatBlur,
            ))
        : null,
    outputDirectoryPath: outputDirectoryPath,
    previewAspectRatio: previewAspectRatio,
    normalizedGuide: const NormalizedRect(
      left: 0.11,
      top: 0.17,
      width: 0.78,
      height: 0.50,
    ),
    mode: mode,
  );
}

void main() {
  group('OcrCoordinateNormalizer', () {
    test('converts Apple Vision bottom-left origin to top-left [0, 1]', () {
      final block = OcrCoordinateNormalizer.fromAppleVisionBox(
        text: 'Charizard ex',
        originX: 0.12,
        originY: 0.10,
        boxWidth: 0.45,
        boxHeight: 0.20,
        confidence: 0.98,
      );

      expect(block.left, closeTo(0.12, 1e-6));
      expect(block.top, closeTo(0.70, 1e-6));
      expect(block.width, closeTo(0.45, 1e-6));
      expect(block.height, closeTo(0.20, 1e-6));
      expect(block.confidence, closeTo(0.98, 1e-6));
    });

    test('normalizes pixel bounding boxes into [0, 1]', () {
      final block = OcrCoordinateNormalizer.fromPixelBox(
        text: 'HP 330',
        pixelLeft: 700,
        pixelTop: 20,
        pixelWidth: 250,
        pixelHeight: 60,
        imageWidth: 1000,
        imageHeight: 200,
        confidence: 0.91,
      );

      expect(block.left, closeTo(0.70, 1e-6));
      expect(block.top, closeTo(0.10, 1e-6));
      expect(block.width, closeTo(0.25, 1e-6));
      expect(block.height, closeTo(0.30, 1e-6));
    });
  });

  group('TopStripParser', () {
    test(
      'ignores small stage headers and picks largest-height name in left zone',
      () {
        final blocks = [
          const OcrTextBlock(
            text: 'STAGE 1',
            left: 0.04,
            top: 0.05,
            width: 0.14,
            height: 0.12,
          ),
          const OcrTextBlock(
            text: 'Evolves from Gimmighoul',
            left: 0.20,
            top: 0.05,
            width: 0.32,
            height: 0.10,
          ),
          const OcrTextBlock(
            text: 'Gholdengo ex',
            left: 0.18,
            top: 0.26,
            width: 0.44,
            height: 0.46,
          ),
          const OcrTextBlock(
            text: 'HP 260',
            left: 0.72,
            top: 0.22,
            width: 0.22,
            height: 0.42,
          ),
        ];

        final parsed = TopStripParser.parse(blocks);
        expect(parsed.cardName, 'Gholdengo ex');
        expect(parsed.hp, 260);
      },
    );
  });

  group('HpParser', () {
    test(
      'repairs OCR digit confusions and enforces 10..400 divisible by 10',
      () {
        expect(HpParser.parse('HP 28O'), 280);
        expect(HpParser.parse('33O HP'), 330);
        expect(HpParser.parse('HP l2O'), 120);
        expect(HpParser.parse('HP 285'), isNull);
        expect(HpParser.parse('HP 0'), isNull);
        expect(HpParser.parse('HP 999'), isNull);
        expect(HpParser.parse('HP 410'), isNull);
      },
    );
  });

  group('CollectorNumberParser', () {
    test('matches strict patterns without mutating alpha prefixes', () {
      final ocrConfused = CollectorNumberParser.parse('O25 / l98');
      expect(ocrConfused, isNotNull);
      expect(ocrConfused!.formatted, '025/198');
      expect(ocrConfused.numerator, '25');
      expect(ocrConfused.denominator, 198);

      final gg = CollectorNumberParser.parse('GG36/GG70');
      expect(gg, isNotNull);
      expect(gg!.formatted, 'GG36/GG70');
      expect(gg.denominator, 70);

      final tg = CollectorNumberParser.parse('TG05/TG30');
      expect(tg, isNotNull);
      expect(tg!.formatted, 'TG05/TG30');

      final swsh = CollectorNumberParser.parse('SWSH 123');
      expect(swsh, isNotNull);
      expect(swsh!.formatted, 'SWSH123');

      final svp = CollectorNumberParser.parse('SVP EN 044');
      expect(svp, isNotNull);
      expect(svp!.formatted, 'SVP 044');
      expect(svp.setCodeHint, 'SVP');
    });

    test('extracts setCode and regulationMark excluding EN/JP', () {
      final meta = CollectorNumberParser.parseBottomMetadata(
        'G OBF EN 125/197',
      );
      expect(meta.regulationMark, 'G');
      expect(meta.setCode, 'OBF');

      expect(normalizeNumber('001'), '1');
      expect(normalizeNumber('000'), '0');
      expect(normalizeNumber('TG05'), 'TG05');
    });

    test('detaches fused regulation marks and trailing rarity symbols', () {
      final f108 = CollectorNumberParser.parse('F108/195★');
      final f108Meta = CollectorNumberParser.parseBottomMetadata('F108/195★');
      expect(f108, isNotNull);
      expect(f108!.formatted, '108/195');
      expect(f108.regulationMarkHint, 'F');
      expect(f108Meta.regulationMark, 'F');

      final etg = CollectorNumberParser.parse('ETG29/TG30*');
      final etgMeta = CollectorNumberParser.parseBottomMetadata('ETG29/TG30*');
      expect(etg, isNotNull);
      expect(etg!.formatted, 'TG29/TG30');
      expect(etg.regulationMarkHint, 'E');
      expect(etgMeta.regulationMark, 'E');
    });

    test('repairs TG and GG subset prefix OCR confusions cleanly', () {
      expect(CollectorNumberParser.parse('T629/TG3O')?.formatted, 'TG29/TG30');
      expect(CollectorNumberParser.parse('1G29/T630')?.formatted, 'TG29/TG30');
      expect(CollectorNumberParser.parse('7G12/TG30')?.formatted, 'TG12/TG30');
      expect(CollectorNumberParser.parse('6G36/GG70')?.formatted, 'GG36/GG70');
      expect(CollectorNumberParser.parse('G636/6G70')?.formatted, 'GG36/GG70');
    });
  });

  group('SlabLabelParser', () {
    test('parses PSA label zones and prefers barcode cert over noisy OCR', () {
      const blocks = [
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
          text: '#125',
          left: 0.05,
          top: 0.52,
          width: 0.20,
          height: 0.14,
        ),
        OcrTextBlock(
          text: 'GEM MT 10',
          left: 0.68,
          top: 0.42,
          width: 0.28,
          height: 0.20,
        ),
        OcrTextBlock(
          text: '84210940',
          left: 0.68,
          top: 0.72,
          width: 0.26,
          height: 0.14,
        ),
      ];

      final parsed = SlabLabelParser.parseBlocks(
        blocks,
        barcodeValue: '84210945',
      );
      expect(parsed.grader, 'PSA');
      expect(parsed.grade, 'GEM MT 10');
      expect(parsed.certNumber, '84210945');
      expect(parsed.certFromBarcode, isTrue);
      expect(parsed.releaseYear, 2023);
      expect(parsed.cardName, 'CHARIZARD EX');
      expect(parsed.collectorNumber?.formatted, '125');
    });
  });

  group('FramePreprocessor Still-JPEG Capture', () {
    test('maps mismatched BoxFit.cover preview vs still photo aspect ratio with +4% padding', () {
      // Decoded portrait photo: 720x1280 (aspect 0.5625)
      // Screen viewport: 390x844 (aspect ~0.462 < 0.5625 -> horizontal crop)
      final rect = FramePreprocessor.computePreviewToFrameCropRect(
        frameWidth: 720,
        frameHeight: 1280,
        previewAspectRatio: 390 / 844,
        guide: const NormalizedRect(
          left: 0.11,
          top: 0.17,
          width: 0.78,
          height: 0.50,
        ),
      );

      expect(rect.x, inInclusiveRange(96, 106));
      expect(rect.x + rect.width, inInclusiveRange(614, 624));
      expect(rect.y, inInclusiveRange(160, 172));
      expect(rect.y + rect.height, inInclusiveRange(902, 914));

      // Still photo taller than preview viewport -> vertical crop & clamp
      final clamped = FramePreprocessor.computePreviewToFrameCropRect(
        frameWidth: 720,
        frameHeight: 1600,
        previewAspectRatio: 0.60,
        guide: const NormalizedRect(
          left: 0.0,
          top: 0.0,
          width: 1.0,
          height: 1.0,
        ),
      );
      expect(clamped.x, 0);
      expect(clamped.width, 720);
      expect(clamped.y, greaterThan(100));
      expect(clamped.y + clamped.height, lessThan(1500));
    });

    test('computes smart ROI normalization bounds (<200px upscale, >1400px downscale)', () {
      expect(
        FramePreprocessor.computeSmartRoiTargetSize(width: 600, height: 110),
        (1200, 220),
      );
      expect(
        FramePreprocessor.computeSmartRoiTargetSize(width: 2800, height: 440),
        (1400, 220),
      );
      expect(
        FramePreprocessor.computeSmartRoiTargetSize(width: 1000, height: 260),
        isNull,
      );
    });

    test('preprocesses still JPEG with non-fatal blur/glare flags, NV21 payloads, and saves card JPEG', () async {
      final tempDir = await Directory.systemTemp.createTemp('grail_photo_prep_');
      addTearDown(() async {
        if (await tempDir.exists()) {
          await tempDir.delete(recursive: true);
        }
      });

      const preprocessor = FramePreprocessor();

      final clean = await preprocessor.preprocessCapturedPhoto(
        _buildCapturedPhotoInput(outputDirectoryPath: tempDir.path),
      );
      expect(clean.isBlurry, isFalse);
      expect(clean.hasGlare, isFalse);
      expect(clean.sharpnessScore, greaterThan(kDefaultSharpnessThreshold));
      expect(clean.croppedCardJpegPath, isNotNull);
      expect(await File(clean.croppedCardJpegPath!).exists(), isTrue);

      final botRaw = clean.bottomStripTriPass!.rawGray;
      expect(botRaw.width.isEven, isTrue);
      expect(botRaw.height.isEven, isTrue);
      expect(botRaw.nv21Bytes?.length, botRaw.width * botRaw.height * 3 ~/ 2);
      expect(botRaw.encodedPngBytes, isNull);

      // Non-fatal blurry photo still produces ROIs & JPEG
      final blurry = await preprocessor.preprocessCapturedPhoto(
        _buildCapturedPhotoInput(flatBlur: true),
      );
      expect(blurry.isBlurry, isTrue);
      expect(blurry.topStrip, isNotNull);
      expect(blurry.bottomStripTriPass, isNotNull);

      // Non-fatal glared photo (>252 luminance across >30%) still produces ROIs
      final glared = await preprocessor.preprocessCapturedPhoto(
        _buildCapturedPhotoInput(darkLuma: 120, lightLuma: 255, checkerStep: 2),
      );
      expect(glared.hasGlare, isTrue);
      expect(glared.glareRatio, greaterThan(0.30));
      expect(glared.bottomStripTriPass, isNotNull);

      // Dark corner (<115) uses inverted Pass 1 even when bright rule box exists on right half.
      final asymmetricJpeg = _buildAsymmetricDarkLeftBrightRightJpeg();
      final asymmetric = await preprocessor.preprocessCapturedPhoto(
        _buildCapturedPhotoInput(jpegBytes: asymmetricJpeg),
      );
      expect(asymmetric.bottomLeftCorner!.isDark, isTrue);
      expect(asymmetric.bottomLeftCorner!.meanLuminance, lessThan(115.0));
      expect(asymmetric.bottomLeftCorner!.pass1Label, 'inverted');
      expect(asymmetric.bottomLeftCorner!.pass2Label, 'hollow_erode');
      expect(asymmetric.bottomLeftCorner!.pass3Label, 'clahe_raw');
      expect(asymmetric.bottomRightCorner!.isDark, isFalse);
      expect(asymmetric.bottomRightCorner!.pass1Label, 'raw');

      // High-zoom corner sizing: ~300px height + 16px border padding on each side = 332px height.
      expect(asymmetric.bottomLeftCorner!.pass1.height, inInclusiveRange(328, 336));
      expect(asymmetric.cardAutoCropped, isFalse);

      // Synthetic sharp white-on-black card rectangle triggers OpenCV auto-crop.
      final cardInTableJpeg = _buildSyntheticCardInSceneJpeg();
      final autoCropped = await preprocessor.preprocessCapturedPhoto(
        _buildCapturedPhotoInput(jpegBytes: cardInTableJpeg),
      );
      expect(autoCropped.cardAutoCropped, isTrue);

      // On-demand debug PNGs include bottom_left_pass1.png and bottom_left_pass2.png.
      final pngs = await FramePreprocessor.encodeDebugRoiPngs(
        croppedCard: clean.croppedCard,
        mode: ScanMode.raw,
        topStrip: clean.topStrip,
        bottomLeftCorner: clean.bottomLeftCorner,
        bottomRightCorner: clean.bottomRightCorner,
        roiTriPass: clean.bottomStripTriPass,
      );
      expect(
        pngs.keys,
        containsAll([
          'cropped_card.png',
          'top_strip.png',
          'bottom_left_pass1.png',
          'bottom_left_pass2.png',
          'bottom_left_pass3.png',
          'bottom_strip_raw.png',
        ]),
      );
    });
  });

  group('CardScanPipeline Single-Shot & ScannerCubit', () {
    test('Raw mode exits after Pass 1 (2 OCR calls) with ocr_raw sources', () async {
      final vision = _StubVisionEngine((callIdx, _) {
        if (callIdx == 0) {
          return const [
            OcrTextBlock(
              text: 'Charizard ex',
              left: 0.1,
              top: 0.2,
              width: 0.4,
              height: 0.4,
            ),
            OcrTextBlock(
              text: 'HP 330',
              left: 0.72,
              top: 0.2,
              width: 0.2,
              height: 0.4,
            ),
          ];
        }
        return const [
          OcrTextBlock(
            text: 'G OBF EN 125/197',
            left: 0.05,
            top: 0.3,
            width: 0.5,
            height: 0.3,
          ),
        ];
      });

      final pipeline = CardScanPipeline(
        preprocessor: const FramePreprocessor(),
        visionEngine: vision,
      );

      // Bright/matte card (mean >= 115) runs raw Pass 1 first.
      final outcome = await pipeline.processCapturedPhoto(
        _buildCapturedPhotoInput(darkLuma: 120, lightLuma: 220),
      );
      expect(vision.ocrCallCount, 2);
      expect(outcome.debugMetrics.ocrPasses, 2);
      expect(outcome.debugMetrics.activeBottomPass, 'raw');
      expect(outcome.extractedData.readyForValidation, isTrue);
      expect(outcome.extractedData.extracted.cardName.value, 'Charizard ex');
      expect(outcome.extractedData.extracted.cardName.source, 'ocr_raw');
      expect(outcome.extractedData.extracted.collectorNumber.value, '125/197');
      expect(outcome.extractedData.extracted.collectorNumber.source, 'ocr_raw');
    });

    test('Raw mode runs bottomLeft hollow Pass 2 and bottomRight Pass 1 fallback', () async {
      final vision = _StubVisionEngine((callIdx, _) {
        if (callIdx == 0) {
          return const [
            OcrTextBlock(
              text: 'Umbreon VMAX',
              left: 0.1,
              top: 0.2,
              width: 0.4,
              height: 0.4,
            ),
          ];
        }
        if (callIdx == 1 || callIdx == 2) {
          return const [
            OcrTextBlock(
              text: 'NOISE',
              left: 0.1,
              top: 0.3,
              width: 0.2,
              height: 0.2,
            ),
          ];
        }
        return const [
          OcrTextBlock(
            text: 'E EVS EN 215/203',
            left: 0.05,
            top: 0.3,
            width: 0.5,
            height: 0.3,
          ),
        ];
      });

      final pipeline = CardScanPipeline(
        preprocessor: const FramePreprocessor(),
        visionEngine: vision,
      );

      // Dark bottomLeft: call 0=topStrip, 1=bl(inverted), 2=bl(hollow_erode), 3=br(inverted) -> 4 calls.
      final outcome = await pipeline.processCapturedPhoto(
        _buildCapturedPhotoInput(darkLuma: 20, lightLuma: 100),
      );
      expect(vision.ocrCallCount, 4);
      expect(outcome.debugMetrics.ocrPasses, 4);
      expect(outcome.debugMetrics.activeBottomPass, 'bottomRight(inverted)');
      expect(outcome.extractedData.extracted.collectorNumber.value, '215/203');
      expect(
        outcome.extractedData.extracted.collectorNumber.source,
        'ocr_inverted',
      );
      expect(outcome.extractedData.extracted.setCode.value, 'EVS');
    });

    test('preserves blurry captures cleanly without aborting OCR', () async {
      final vision = _StubVisionEngine((callIdx, _) {
        if (callIdx == 0) {
          return const [
            OcrTextBlock(
              text: 'Pikachu',
              left: 0.1,
              top: 0.2,
              width: 0.4,
              height: 0.4,
            ),
          ];
        }
        return const [
          OcrTextBlock(
            text: 'G SV1 EN 025/198',
            left: 0.1,
            top: 0.3,
            width: 0.5,
            height: 0.3,
          ),
        ];
      });

      final pipeline = CardScanPipeline(
        preprocessor: const FramePreprocessor(),
        visionEngine: vision,
      );

      final outcome = await pipeline.processCapturedPhoto(
        _buildCapturedPhotoInput(flatBlur: true),
      );
      expect(outcome.extractedData.captureMetrics.isBlurry, isTrue);
      expect(outcome.extractedData.readyForValidation, isFalse);
      expect(outcome.extractedData.extracted.cardName.value, 'Pikachu');
      expect(outcome.extractedData.extracted.collectorNumber.value, '025/198');
    });

    test('Graded mode merges barcode certNumber priority and CLAHE fallback', () async {
      final vision = _StubVisionEngine(
        (callIdx, _) {
          if (callIdx == 0) {
            return const [
              OcrTextBlock(
                text: 'PSA',
                left: 0.72,
                top: 0.08,
                width: 0.20,
                height: 0.14,
              ),
            ];
          }
          return const [
            OcrTextBlock(
              text: 'PSA',
              left: 0.72,
              top: 0.08,
              width: 0.20,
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
          ];
        },
        barcodeHandler: (_) => const ['84210945'],
      );

      final pipeline = CardScanPipeline(
        preprocessor: const FramePreprocessor(),
        visionEngine: vision,
      );

      final outcome = await pipeline.processCapturedPhoto(
        _buildCapturedPhotoInput(mode: ScanMode.graded),
      );
      expect(vision.ocrCallCount, 2);
      expect(outcome.extractedData.graded?.grader.value, 'PSA');
      expect(outcome.extractedData.graded?.grade.value, 'GEM MT 10');
      expect(outcome.extractedData.graded?.certNumber.value, '84210945');
      expect(outcome.extractedData.graded?.certNumber.source, 'barcode');
      expect(outcome.extractedData.graded?.certFromBarcode, isTrue);
      expect(outcome.extractedData.readyForValidation, isTrue);
    });

    test('ScannerCubit deletes temp photo file after capture and supports on-demand Save Debug ROIs', () async {
      final tempRoot = await Directory.systemTemp.createTemp('grail_cubit_cap_');
      addTearDown(() async {
        if (await tempRoot.exists()) {
          await tempRoot.delete(recursive: true);
        }
      });

      final rawPhotoFile = File('${tempRoot.path}/camera_temp.jpg');
      await rawPhotoFile.writeAsBytes(_buildSyntheticJpeg());

      var hapticCount = 0;
      List<String>? sharedPaths;
      String? sharedSubject;
      final cubit = ScannerCubit(
        pipeline: CardScanPipeline(
          preprocessor: const FramePreprocessor(),
          visionEngine: _StubVisionEngine((callIdx, _) {
            if (callIdx == 0) {
              return const [
                OcrTextBlock(
                  text: 'Pikachu',
                  left: 0.1,
                  top: 0.2,
                  width: 0.3,
                  height: 0.3,
                ),
              ];
            }
            return const [
              OcrTextBlock(
                text: 'G MEW EN 025/165',
                left: 0.1,
                top: 0.3,
                width: 0.5,
                height: 0.3,
              ),
            ];
          }),
        ),
        hapticFeedback: () async => hapticCount++,
        tempDirectoryProvider: () async => tempRoot,
        debugFileSharer: (paths, {subject, text}) async {
          sharedPaths = paths;
          sharedSubject = subject;
        },
      );
      addTearDown(cubit.close);

      cubit.setCameraReady(true);
      await cubit.captureAndExtract(
        photoPath: rawPhotoFile.path,
        viewportSize: const Size(390, 844),
      );

      expect(hapticCount, 1);
      expect(await rawPhotoFile.exists(), isFalse);
      expect(cubit.state.capturedData, isNotNull);
      expect(cubit.state.capturedData!.croppedCardJpegPath, isNotNull);
      expect(
        await File(cubit.state.capturedData!.croppedCardJpegPath!).exists(),
        isTrue,
      );
      expect(cubit.state.hasDebugSnapshots, isTrue);

      await cubit.saveDebugRois();
      expect(cubit.state.savedDebugRoisPath, isNotNull);
      final savedDir = Directory(cubit.state.savedDebugRoisPath!);
      final savedNames = savedDir
          .listSync()
          .whereType<File>()
          .map((f) => f.uri.pathSegments.last)
          .toList()
        ..sort();
      expect(
        savedNames.every(
          (name) => RegExp(r'^\d{8}_\d{4}_.+\.(png|jpg|json)$').hasMatch(name),
        ),
        isTrue,
      );
      expect(savedNames.any((n) => n.endsWith('_cropped_card.png')), isTrue);
      expect(savedNames.any((n) => n.endsWith('_topStrip.png')), isTrue);
      expect(
        savedNames.any((n) => n.endsWith('_bottomLeft_pass1_inverted.png')),
        isTrue,
      );
      expect(
        savedNames.any((n) => n.endsWith('_bottomLeft_pass2_hollow_erode.png')),
        isTrue,
      );

      await cubit.shareDebugRois();
      expect(sharedPaths, isNotNull);
      expect(sharedPaths!.length, savedNames.length);
      expect(sharedSubject, contains('Grail OCR Debug ROIs'));

      // Direct share without prior saveDebugRois() saves first and shares.
      sharedPaths = null;
      cubit.retakeCapture();
      await rawPhotoFile.writeAsBytes(_buildSyntheticJpeg());
      await cubit.captureAndExtract(
        photoPath: rawPhotoFile.path,
        viewportSize: const Size(390, 844),
      );
      expect(cubit.state.savedDebugRoisPath, isNull);
      await cubit.shareDebugRois();
      expect(cubit.state.savedDebugRoisPath, isNotNull);
      expect(sharedPaths, isNotNull);
      expect(sharedPaths!.length, savedNames.length);

      cubit.retakeCapture();
      expect(cubit.state.capturedData, isNull);
    });

    test('ScannerCubit beginCapture guards concurrent captures, tracks captureStatus, and supports cancelCapture', () async {
      final tempRoot = await Directory.systemTemp.createTemp('grail_cubit_guard_');
      addTearDown(() async {
        if (await tempRoot.exists()) {
          await tempRoot.delete(recursive: true);
        }
      });

      final cubit = ScannerCubit(
        pipeline: CardScanPipeline(
          preprocessor: const FramePreprocessor(),
          visionEngine: _StubVisionEngine((_, _) => const []),
        ),
        hapticFeedback: () async {},
        tempDirectoryProvider: () async => tempRoot,
      );
      addTearDown(cubit.close);

      // Camera not ready -> beginCapture rejected.
      expect(cubit.beginCapture(status: 'Focusing...'), isFalse);
      expect(cubit.state.isCapturing, isFalse);

      cubit.setCameraReady(true);
      expect(cubit.beginCapture(status: 'Focusing...'), isTrue);
      expect(cubit.state.isCapturing, isTrue);
      expect(cubit.state.captureStatus, 'Focusing...');

      // Concurrent beginCapture rejected while in-flight.
      expect(cubit.beginCapture(status: 'Capturing...'), isFalse);

      cubit.updateCaptureStatus('Capturing...');
      expect(cubit.state.captureStatus, 'Capturing...');

      // Unmarked concurrent captureAndExtract is rejected and cleans up temp file.
      final rejectedPhoto = File('${tempRoot.path}/rejected.jpg')
        ..writeAsBytesSync(_buildSyntheticJpeg());
      await cubit.captureAndExtract(
        photoPath: rejectedPhoto.path,
        viewportSize: const Size(390, 844),
      );
      expect(await rejectedPhoto.exists(), isFalse);
      expect(cubit.state.isCapturing, isTrue);

      cubit.cancelCapture();
      expect(cubit.state.isCapturing, isFalse);
      expect(cubit.state.captureStatus, isNull);

      // Active capture session proceeds to extraction and clears status on finish.
      expect(cubit.beginCapture(status: 'Capturing...'), isTrue);
      final acceptedPhoto = File('${tempRoot.path}/accepted.jpg')
        ..writeAsBytesSync(_buildSyntheticJpeg());
      await cubit.captureAndExtract(
        photoPath: acceptedPhoto.path,
        viewportSize: const Size(390, 844),
        fromActiveCaptureSession: true,
        focusMs: 465,
        afLockApplied: true,
        aeLockApplied: false,
      );
      expect(await acceptedPhoto.exists(), isFalse);
      expect(cubit.state.isCapturing, isFalse);
      expect(cubit.state.captureStatus, isNull);
      expect(cubit.state.capturedData, isNotNull);
      expect(cubit.state.debugMetrics.focusMs, 465);
      expect(cubit.state.debugMetrics.afLockApplied, isTrue);
      expect(cubit.state.debugMetrics.aeLockApplied, isFalse);
      expect(
        cubit.state.capturedData!.captureMetrics.toJson().containsKey('focusMs'),
        isFalse,
      );

      // setCameraReady(false) (e.g. lifecycle pause/dispose) clears in-flight capture state.
      expect(cubit.beginCapture(status: 'Focusing...'), isTrue);
      cubit.setCameraReady(false);
      expect(cubit.state.isCapturing, isFalse);
      expect(cubit.state.captureStatus, isNull);
    });

    test('serializes single-shot ExtractedCardData.toJson() schema cleanly', () {
      const data = ExtractedCardData(
        mode: ScanMode.graded,
        readyForValidation: true,
        captureMetrics: CaptureMetrics(
          sharpnessScore: 142.5,
          glareRatio: 0.032,
          isBlurry: false,
          hasGlare: false,
          prepMs: 28,
          ocrMs: 84,
          totalMs: 112,
          ocrPassesUsed: 2,
        ),
        extracted: ExtractedFieldsPayload(
          cardName: ExtractedField<String>(
            value: 'CHARIZARD EX',
            source: 'ocr_clahe',
          ),
          collectorNumber: ExtractedField<String>(
            value: '125',
            source: 'ocr_clahe',
          ),
          setCode: ExtractedField<String>(
            value: 'OBF',
            source: 'ocr_clahe',
          ),
        ),
        graded: GradedExtractionData(
          grader: ExtractedField<String>(value: 'PSA', source: 'ocr_raw'),
          grade: ExtractedField<String>(
            value: 'GEM MT 10',
            source: 'ocr_clahe',
          ),
          certNumber: ExtractedField<String>(
            value: '84210945',
            source: 'barcode',
          ),
          certFromBarcode: true,
          releaseYear: 2023,
          setLine: '2023 POKEMON OBF EN',
        ),
        rawLines: ['PSA', 'CHARIZARD EX', '#125'],
        croppedCardJpegPath: '/tmp/grail_card_123.jpg',
      );

      final json = data.toJson();
      expect(json['mode'], 'graded');
      expect(json['readyForValidation'], isTrue);
      expect(json['croppedCardJpegPath'], '/tmp/grail_card_123.jpg');

      final metrics = json['captureMetrics']! as Map<String, Object?>;
      expect(metrics['sharpnessScore'], 142.5);
      expect(metrics['prepMs'], 28);
      expect(metrics['ocrMs'], 84);
      expect(metrics['totalMs'], 112);
      expect(metrics['ocrPassesUsed'], 2);

      final extracted = json['extracted']! as Map<String, Object?>;
      final nameJson = extracted['cardName']! as Map<String, Object?>;
      expect(nameJson['value'], 'CHARIZARD EX');
      expect(nameJson['source'], 'ocr_clahe');

      final graded = json['graded']! as Map<String, Object?>;
      expect(graded['certSource'], 'barcode');
      expect(graded['releaseYear'], 2023);
    });
  });
}
