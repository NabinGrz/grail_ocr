import 'dart:io';
import 'dart:typed_data';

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
import 'package:grail_ocr/src/features/scanner/domain/services/scan_consensus_tracker.dart';
import 'package:grail_ocr/src/features/scanner/presentation/bloc/scanner_cubit.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

class _StubVisionEngine implements OnDeviceVisionEngine {
  _StubVisionEngine(this.handler);

  final List<OcrTextBlock> Function(int callIndex, VisionImagePayload image)
  handler;
  int ocrCallCount = 0;

  @override
  Future<List<OcrTextBlock>> recognizeText(VisionImagePayload image) async {
    final idx = ocrCallCount++;
    return handler(idx, image);
  }

  @override
  Future<List<String>> detectBarcodes(VisionImagePayload image) async =>
      const [];

  @override
  Future<void> dispose() async {}
}

RawFrameInput _buildSyntheticYuvFrame({
  int width = 1280,
  int height = 720,
  int sensorOrientation = 90,
  double previewAspectRatio = 390 / 844,
  int darkY = 40,
  int lightY = 180,
  int checkerStep = 4,
  bool flatBlur = false,
  bool captureDebugSnapshot = false,
}) {
  final y = Uint8List(width * height);
  final uvLen = (width ~/ 2) * (height ~/ 2);
  final u = Uint8List(uvLen)..fillRange(0, uvLen, 128);
  final v = Uint8List(uvLen)..fillRange(0, uvLen, 128);

  if (flatBlur) {
    y.fillRange(0, y.length, darkY);
  } else {
    for (var r = 0; r < height; r++) {
      for (var c = 0; c < width; c++) {
        y[r * width + c] = ((r ~/ checkerStep + c ~/ checkerStep) % 2 == 0)
            ? darkY
            : lightY;
      }
    }
  }

  return RawFrameInput(
    planes: [y, u, v],
    bytesPerRow: [width, width ~/ 2, width ~/ 2],
    bytesPerPixel: const [1, 1, 1],
    width: width,
    height: height,
    format: RawImageFormat.yuv420,
    sensorOrientation: sensorOrientation,
    previewAspectRatio: previewAspectRatio,
    normalizedGuide: const NormalizedRect(
      left: 0.11,
      top: 0.17,
      width: 0.78,
      height: 0.50,
    ),
    mode: ScanMode.raw,
    captureDebugSnapshot: captureDebugSnapshot,
  );
}

RawFrameInput _buildSyntheticBgraFrame({
  int width = 720,
  int height = 1280,
  int darkLuma = 160,
  int lightLuma = 250,
  int checkerStep = 4,
}) {
  final bgra = Uint8List(width * height * 4);
  for (var r = 0; r < height; r++) {
    for (var c = 0; c < width; c++) {
      final v = ((r ~/ checkerStep + c ~/ checkerStep) % 2 == 0)
          ? darkLuma
          : lightLuma;
      final idx = (r * width + c) * 4;
      bgra[idx] = v;
      bgra[idx + 1] = v;
      bgra[idx + 2] = v;
      bgra[idx + 3] = 255;
    }
  }
  return RawFrameInput(
    planes: [bgra],
    bytesPerRow: [width * 4],
    bytesPerPixel: const [4],
    width: width,
    height: height,
    format: RawImageFormat.bgra8888,
    sensorOrientation: 0,
    previewAspectRatio: 390 / 844,
    normalizedGuide: const NormalizedRect(
      left: 0.11,
      top: 0.17,
      width: 0.78,
      height: 0.50,
    ),
    mode: ScanMode.raw,
    captureDebugSnapshot: false,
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

  group('FramePreprocessor Alignment & Gates', () {
    test('maps mismatched BoxFit.cover screen vs camera aspect ratio with +4% padding', () {
      // Camera upright frame: 720x1280 (aspect 0.5625)
      // Screen viewport: 390x844 (aspect ~0.462 < 0.5625 -> horizontal crop)
      // visibleH = 1280, visibleW = 1280 * (390/844) = 591.47, offsetX = 64.27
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

      // Expected padded normalized bounds:
      // normLeft = (64.27 + 0.11*591.47)/720 = 0.1796 -> -0.04 => ~0.1396 (~101px)
      // normRight = (64.27 + 0.89*591.47)/720 = 0.8204 -> +0.04 => ~0.8604 (~619px)
      expect(rect.x, inInclusiveRange(96, 106));
      expect(rect.x + rect.width, inInclusiveRange(614, 624));
      expect(rect.y, inInclusiveRange(160, 172));
      expect(rect.y + rect.height, inInclusiveRange(902, 914));

      // Edge-clamping test when guide touches [0, 1] and frame is taller than viewport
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

    test('enforces relaxed blur (40.0) and glare (>252, >30%) gates and skips live JPEG encode', () async {
      const preprocessor = FramePreprocessor();

      // Clean frame with sharpness > 40 and no glare
      final okResult = await preprocessor.process(_buildSyntheticYuvFrame());
      expect(okResult.isBlurry, isFalse);
      expect(okResult.isGlared, isFalse);
      expect(okResult.sharpnessScore, greaterThan(kDefaultSharpnessThreshold));
      expect(okResult.croppedCard, isNotNull);
      expect(okResult.bottomStripTriPass, isNotNull);

      // On-demand JPEG encoding works cleanly
      final jpeg = await FramePreprocessor.encodeCroppedCardJpeg(
        okResult.croppedCard!,
      );
      expect(jpeg, isNotEmpty);

      // White border / bright card at luminance 250 (< 252) must NOT trip glare gate!
      // Tested with BGRA (exact 1:1 luminance) and studio-range BT.601 YUV (lightY: 230).
      final brightBgraNonGlare = await preprocessor.process(
        _buildSyntheticBgraFrame(darkLuma: 160, lightLuma: 250),
      );
      expect(brightBgraNonGlare.isGlared, isFalse);

      final brightYuvNonGlare = await preprocessor.process(
        _buildSyntheticYuvFrame(darkY: 160, lightY: 230),
      );
      expect(brightYuvNonGlare.isGlared, isFalse);

      // Blown-out reflection at luminance 255 (> 252) across > 30% of pixels trips glare gate.
      final blownGlare = await preprocessor.process(
        _buildSyntheticYuvFrame(darkY: 120, lightY: 255, checkerStep: 2),
      );
      expect(blownGlare.isGlared, isTrue);
      expect(blownGlare.glareRatio, greaterThan(0.30));

      // Flat blurry frame is rejected by blur gate (< 40.0).
      final blurry = await preprocessor.process(
        _buildSyntheticYuvFrame(flatBlur: true),
      );
      expect(blurry.isBlurry, isTrue);
      expect(blurry.sharpnessScore, lessThan(40.0));
    });

    test('maps upright rotated crop rect back to raw sensor coordinates for 0/90/180/270', () {
      final rot90 = cv.Rect(100, 200, 400, 600);
      final raw90 = FramePreprocessor.rotatedRectToRawRect(
        rot90,
        rawWidth: 1280,
        rawHeight: 720,
        sensorOrientation: 90,
      );
      expect(raw90.x, 200);
      expect(raw90.y, 720 - (100 + 400));
      expect(raw90.width, 600);
      expect(raw90.height, 400);

      final raw270 = FramePreprocessor.rotatedRectToRawRect(
        rot90,
        rawWidth: 1280,
        rawHeight: 720,
        sensorOrientation: 270,
      );
      expect(raw270.x, 1280 - (200 + 600));
      expect(raw270.y, 100);
      expect(raw270.width, 600);
      expect(raw270.height, 400);

      final raw180 = FramePreprocessor.rotatedRectToRawRect(
        cv.Rect(50, 80, 300, 500),
        rawWidth: 720,
        rawHeight: 1280,
        sensorOrientation: 180,
      );
      expect(raw180.x, 720 - (50 + 300));
      expect(raw180.y, 1280 - (80 + 500));
      expect(raw180.width, 300);
      expect(raw180.height, 500);
    });

    test('produces even-dimension NV21 payloads with zero PNG encoding unless captureDebugSnapshot is true', () async {
      const preprocessor = FramePreprocessor();

      final fastResult = await preprocessor.process(_buildSyntheticYuvFrame());
      final top = fastResult.topStrip!;
      final botRaw = fastResult.bottomStripTriPass!.rawGray;

      expect(top.encodedPngBytes, isNull);
      expect(botRaw.encodedPngBytes, isNull);
      expect(top.width.isEven, isTrue);
      expect(top.height.isEven, isTrue);
      expect(botRaw.width.isEven, isTrue);
      expect(botRaw.height.isEven, isTrue);
      expect(top.nv21Bytes?.length, top.width * top.height * 3 ~/ 2);
      expect(top.grayBytes?.length, top.width * top.height);
      expect(botRaw.nv21Bytes?.length, botRaw.width * botRaw.height * 3 ~/ 2);
      expect(botRaw.grayBytes?.length, botRaw.width * botRaw.height);

      // Verify neutral chroma (0x80 == 128) in trailing UV section of NV21.
      final ySize = botRaw.width * botRaw.height;
      expect(botRaw.nv21Bytes![ySize], 128);
      expect(botRaw.nv21Bytes!.last, 128);

      // Deferred color JPEG still encodes cleanly when lock is triggered.
      final jpeg = await FramePreprocessor.encodeCroppedCardJpeg(
        fastResult.croppedCard!,
      );
      expect(jpeg, isNotEmpty);

      // On-demand debug snapshot attaches PNG bytes.
      final snapshotResult = await preprocessor.process(
        _buildSyntheticYuvFrame(captureDebugSnapshot: true),
      );
      expect(snapshotResult.topStrip?.encodedPngBytes, isNotEmpty);
      expect(snapshotResult.bottomStripTriPass?.rawGray.encodedPngBytes, isNotEmpty);
    });
  });

  group('CardScanPipeline Pass Execution', () {
    test(
      'exits after 2 concurrent OCR calls when bottomStrip Pass 1 matches',
      () async {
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

        final outcome = await pipeline.processFrame(_buildSyntheticYuvFrame());
        expect(vision.ocrCallCount, 2);
        expect(outcome.debugMetrics.activeBottomPass, 'raw');
        expect(outcome.extractionResult?.cardName, 'Charizard ex');
        expect(outcome.extractionResult?.collectorNumber, '125/197');
        expect(outcome.extractionResult?.hp, 330);
      },
    );

    test(
      'falls back to inverted Pass 2 on dark ROI when Pass 1 misses',
      () async {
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
              OcrTextBlock(
                text: 'HP 310',
                left: 0.72,
                top: 0.2,
                width: 0.2,
                height: 0.4,
              ),
            ];
          }
          if (callIdx == 1) {
            // Pass 1 (raw) yields noise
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
          // Pass 2 (inverted for dark ROI mean luminance < 90) succeeds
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

        // Dark ROI (mean luminance < 90)
        final outcome = await pipeline.processFrame(
          _buildSyntheticYuvFrame(darkY: 20, lightY: 110),
        );
        expect(vision.ocrCallCount, 3);
        expect(outcome.debugMetrics.activeBottomPass, 'inverted');
        expect(outcome.debugMetrics.ocrPasses, 3);
        expect(outcome.debugMetrics.parsedName, 'Umbreon VMAX');
        expect(outcome.debugMetrics.parsedNumber, '215/203');
        expect(outcome.extractionResult?.collectorNumber, '215/203');
        expect(outcome.extractionResult?.setCode, 'EVS');
      },
    );

    test(
      'skips fallback passes on unaligned frames with empty topStrip and reports stage telemetry',
      () async {
        final vision = _StubVisionEngine((_, _) => const []);
        final pipeline = CardScanPipeline(
          preprocessor: const FramePreprocessor(),
          visionEngine: vision,
        );

        final outcome = await pipeline.processFrame(_buildSyntheticYuvFrame());
        expect(vision.ocrCallCount, 2);
        expect(outcome.debugMetrics.ocrPasses, 2);
        expect(outcome.debugMetrics.prepMs, greaterThanOrEqualTo(0));
        expect(outcome.debugMetrics.ocrMs, greaterThanOrEqualTo(0));
        expect(outcome.debugMetrics.latencyMs, greaterThanOrEqualTo(0));
        expect(outcome.debugMetrics.activeBottomPass, 'raw');
      },
    );

    test(
      'caps fallback to at most 1 pass per frame even when both passes miss',
      () async {
        final vision = _StubVisionEngine((callIdx, _) {
          if (callIdx == 0) {
            return const [
              OcrTextBlock(
                text: 'Pikachu',
                left: 0.1,
                top: 0.2,
                width: 0.3,
                height: 0.3,
              ),
              OcrTextBlock(
                text: 'HP 60',
                left: 0.7,
                top: 0.2,
                width: 0.2,
                height: 0.3,
              ),
            ];
          }
          return const [
            OcrTextBlock(
              text: 'UNREADABLE',
              left: 0.1,
              top: 0.3,
              width: 0.2,
              height: 0.2,
            ),
          ];
        });
        final pipeline = CardScanPipeline(
          preprocessor: const FramePreprocessor(),
          visionEngine: vision,
        );

        final outcome = await pipeline.processFrame(_buildSyntheticYuvFrame());
        expect(vision.ocrCallCount, 3);
        expect(outcome.debugMetrics.ocrPasses, 3);
        expect(outcome.debugMetrics.activeBottomPass, 'clahe');
      },
    );

    test(
      'ScannerCubit encodes debug PNGs only on one-shot captureDebugSnapshotNextFrame',
      () async {
        final tempRoot = await Directory.systemTemp.createTemp('grail_cubit_test_');
        addTearDown(() async {
          if (await tempRoot.exists()) {
            await tempRoot.delete(recursive: true);
          }
        });

        final vision = _StubVisionEngine((callIdx, _) {
          if (callIdx % 2 == 0) {
            return const [
              OcrTextBlock(
                text: 'Pikachu',
                left: 0.1,
                top: 0.2,
                width: 0.3,
                height: 0.3,
              ),
              OcrTextBlock(
                text: 'HP 60',
                left: 0.7,
                top: 0.2,
                width: 0.2,
                height: 0.3,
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

        final cubit = ScannerCubit(
          pipeline: CardScanPipeline(
            preprocessor: const FramePreprocessor(),
            visionEngine: vision,
          ),
          consensusTracker: ScanConsensusTracker(),
          minFrameInterval: Duration.zero,
          hapticFeedback: () async {},
          tempDirectoryProvider: () async => tempRoot,
        );
        addTearDown(cubit.close);

        cubit.setCameraReady(true);
        cubit.toggleDebugOverlay();

        // Normal frame with debug overlay open -> zero PNG capture
        await cubit.processCameraFrame(_buildSyntheticYuvFrame);
        expect(cubit.captureDebugSnapshotNextFrame, isFalse);
        expect(cubit.state.savedDebugRoisPath, isNull);

        // One-shot trigger -> next sharp frame writes PNGs and clears flag
        cubit.saveDebugRois();
        expect(cubit.captureDebugSnapshotNextFrame, isTrue);

        await cubit.processCameraFrame(_buildSyntheticYuvFrame);
        expect(cubit.captureDebugSnapshotNextFrame, isFalse);
        expect(cubit.state.savedDebugRoisPath, isNotNull);
        final savedDir = Directory(cubit.state.savedDebugRoisPath!);
        expect(await savedDir.exists(), isTrue);
        expect(
          await File('${savedDir.path}/cropped_card.png').exists(),
          isTrue,
        );
        expect(
          await File('${savedDir.path}/top_strip.png').exists(),
          isTrue,
        );
      },
    );
  });

  group('ScanConsensusTracker & ExtractedCardData', () {
    FrameExtractionResult makeRawFrame({
      required String name,
      required String number,
      double sharpness = 120.0,
      CroppedCardSnapshot? snapshot,
      int? hp = 160,
      String? setCode = 'MEW',
      String? regMark = 'G',
    }) {
      return FrameExtractionResult(
        mode: ScanMode.raw,
        sharpnessScore: sharpness,
        glareRatio: 0.02,
        cardName: name,
        collectorNumber: number,
        hp: hp,
        setCode: setCode,
        regulationMark: regMark,
        rawLines: [name, number],
        croppedCard: snapshot,
      );
    }

    test('merges 1-char cardName jitter, locks in 2 frames, and retains sharpest snapshot', () {
      final tracker = ScanConsensusTracker();
      final snap1 = CroppedCardSnapshot(
        bgrBytes: Uint8List.fromList([1, 2, 3]),
        width: 1,
        height: 1,
      );
      final snap2 = CroppedCardSnapshot(
        bgrBytes: Uint8List.fromList([4, 5, 6]),
        width: 1,
        height: 1,
      );

      final d1 = tracker.recordFrame(
        makeRawFrame(
          name: 'Charizard ex',
          number: '199/165',
          sharpness: 180.0,
          snapshot: snap1,
        ),
      );
      expect(d1.isLocked, isFalse);

      // Minor 1-char OCR jitter ("Charizard cx") + trailing punctuation
      final d2 = tracker.recordFrame(
        makeRawFrame(
          name: 'Charizard cx.',
          number: '199/165',
          sharpness: 135.0,
          snapshot: snap2,
        ),
      );
      expect(d2.isLocked, isTrue);
      expect(d2.sharpestCroppedCard, snap1);
      expect(d2.extractedData.readyForValidation, isTrue);
      expect(d2.extractedData.extracted.cardName.value, 'Charizard ex');
      expect(d2.extractedData.extracted.cardName.votes, 2);
      expect(d2.extractedData.extracted.collectorNumber.value, '199/165');
    });

    test('fast-locks when collectorNumber (>=2) and HP (>=2) stabilize with any name', () {
      final tracker = ScanConsensusTracker();
      tracker.recordFrame(
        makeRawFrame(name: 'Gholdengo ex', number: '139/182', hp: 260),
      );
      final d2 = tracker.recordFrame(
        makeRawFrame(name: 'Gholdengo', number: '139/182', hp: 260),
      );

      expect(d2.isLocked, isTrue);
      expect(d2.extractedData.extracted.collectorNumber.value, '139/182');
      expect(d2.extractedData.extracted.hp.value, 260);
    });

    test(
      'resolves character-by-character majority voting on same-length numbers',
      () {
        final tracker = ScanConsensusTracker();
        tracker.recordFrame(
          makeRawFrame(name: 'Charizard ex', number: '199/16S'),
        );
        tracker.recordFrame(makeRawFrame(name: 'Gholdengo', number: '19S/165'));
        tracker.recordFrame(
          makeRawFrame(name: 'Charizard ex', number: 'I99/165'),
        );
        final d4 = tracker.recordFrame(
          makeRawFrame(name: 'Charizard ex', number: '199/l65'),
        );

        expect(d4.isLocked, isTrue);
        expect(d4.extractedData.extracted.collectorNumber.value, '199/165');
        expect(d4.extractedData.extracted.cardName.value, 'Charizard ex');
      },
    );

    test(
      'locks graded slab in 2 frames with grader + grade + barcode certNumber',
      () {
        final tracker = ScanConsensusTracker();
        const f1 = FrameExtractionResult(
          mode: ScanMode.graded,
          sharpnessScore: 95.0,
          glareRatio: 0.02,
          grader: 'PSA',
          grade: 'GEM MT 10',
          certNumber: '84210945',
          certFromBarcode: true,
        );
        expect(tracker.recordFrame(f1).isLocked, isFalse);
        final d2 = tracker.recordFrame(f1);
        expect(d2.isLocked, isTrue);
        expect(d2.extractedData.graded?.certFromBarcode, isTrue);
      },
    );

    test('rejects noisy unstabilized frames', () {
      final tracker = ScanConsensusTracker();
      final noisyFrames = [
        makeRawFrame(name: 'Pikachu', number: '025/198', hp: 40),
        makeRawFrame(name: 'Raichu', number: '026/198', hp: 90),
        makeRawFrame(name: 'Charmander', number: '004/198', hp: 50),
        makeRawFrame(name: 'Squirtle', number: '007/198', hp: 60),
      ];

      for (final frame in noisyFrames) {
        final decision = tracker.recordFrame(frame);
        expect(decision.isLocked, isFalse);
        expect(decision.extractedData.readyForValidation, isFalse);
      }
    });

    test('serializes ExtractedCardData.toJson() schema cleanly', () {
      const data = ExtractedCardData(
        mode: ScanMode.graded,
        readyForValidation: true,
        captureMetrics: CaptureMetrics(
          framesEvaluated: 4,
          sharpnessScore: 142.5,
          glareRatio: 0.032,
        ),
        extracted: ExtractedFieldsPayload(
          cardName: ExtractedField<String>(value: 'CHARIZARD EX', votes: 4),
          collectorNumber: ExtractedField<String>(value: '125', votes: 3),
          setCode: ExtractedField<String>(value: 'OBF', votes: 3),
          regulationMark: ExtractedField<String>(value: 'G', votes: 2),
          hp: ExtractedField<int>(value: 330, votes: 3),
        ),
        graded: GradedExtractionData(
          grader: ExtractedField<String>(value: 'PSA', votes: 4),
          grade: ExtractedField<String>(value: 'GEM MT 10', votes: 3),
          certNumber: ExtractedField<String>(value: '84210945', votes: 4),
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
      expect(json['rawLines'], ['PSA', 'CHARIZARD EX', '#125']);

      final metrics = json['captureMetrics']! as Map<String, Object?>;
      expect(metrics['framesEvaluated'], 4);
      expect(metrics['sharpnessScore'], 142.5);
      expect(metrics['glareRatio'], 0.032);

      final graded = json['graded']! as Map<String, Object?>;
      expect(graded['certSource'], 'barcode');
      expect(graded['releaseYear'], 2023);
    });
  });
}
