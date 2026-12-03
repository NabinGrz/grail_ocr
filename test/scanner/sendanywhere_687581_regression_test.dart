import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:grail_ocr/src/features/scanner/data/vision/frame_preprocessor.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/ocr_text_block.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/scan_mode.dart';
import 'package:grail_ocr/src/features/scanner/domain/parsers/collector_number_parser.dart';
import 'package:grail_ocr/src/features/scanner/domain/parsers/hp_parser.dart';
import 'package:grail_ocr/src/features/scanner/domain/parsers/top_strip_parser.dart';
import 'package:grail_ocr/src/features/scanner/domain/services/card_scan_pipeline.dart';
import 'package:grail_ocr/src/features/scanner/domain/services/on_device_vision_engine.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

const String _fixtureDir = 'test/scanner/fixtures/sendanywhere_687581';

class _ReplayVisionEngine implements OnDeviceVisionEngine {
  _ReplayVisionEngine(this.handler);

  final List<OcrTextBlock> Function(int callIndex, VisionImagePayload image)
      handler;
  int callCount = 0;

  @override
  Future<List<OcrTextBlock>> recognizeText(VisionImagePayload image) async =>
      handler(callCount++, image);

  @override
  Future<List<String>> detectBarcodes(VisionImagePayload image) async =>
      const [];

  @override
  Future<void> dispose() async {}
}

Uint8List _embedCroppedCardInFrameJpeg(String cardPngPath) {
  final pngBytes = File(cardPngPath).readAsBytesSync();
  final card = cv.imdecode(pngBytes, cv.IMREAD_COLOR);
  expect(card.isEmpty, isFalse, reason: 'Failed to decode $cardPngPath');

  const frameW = 1080;
  const frameH = 1920;
  // Place card cleanly inside the default (0.11, 0.17, 0.78, 0.50) guide on 390/844.
  final guideRect = FramePreprocessor.computePreviewToFrameCropRect(
    frameWidth: frameW,
    frameHeight: frameH,
    previewAspectRatio: 390 / 844,
    guide: const NormalizedRect(
      left: 0.11,
      top: 0.17,
      width: 0.78,
      height: 0.50,
    ),
    paddingNormalized: 0.0,
  );

  final frame = cv.Mat.create(rows: frameH, cols: frameW, r: 30, g: 30, b: 30);
  final resized = cv.resize(
    card,
    (guideRect.width, guideRect.height),
    interpolation: cv.INTER_LINEAR,
  );
  try {
    final roi = frame.region(guideRect);
    try {
      resized.copyTo(roi);
    } finally {
      roi.dispose();
    }
    final (ok, jpg) = cv.imencode('.jpg', frame);
    expect(ok, isTrue);
    return jpg;
  } finally {
    resized.dispose();
    frame.dispose();
    card.dispose();
  }
}

void main() {
  group('SendAnywhere_687581 Real Capture Fixtures & Regressions', () {
    test('contains all 35 real capture fixture PNGs', () {
      final pngs = Directory(_fixtureDir)
          .listSync()
          .whereType<File>()
          .where((f) => f.path.endsWith('.png'))
          .toList();
      expect(pngs.length, 35);
    });

    test('FramePreprocessor processes Bellibolt ex and Skuntank V real card fixtures with updated corner bounds', () async {
      const preprocessor = FramePreprocessor();

      final belliboltPre = await preprocessor.preprocessCapturedPhoto(
        CapturedPhotoInput(
          jpegBytes: _embedCroppedCardInFrameJpeg(
            '$_fixtureDir/20261203_1043_cropped_card.png',
          ),
          previewAspectRatio: 390 / 844,
          normalizedGuide: const NormalizedRect(
            left: 0.11,
            top: 0.17,
            width: 0.78,
            height: 0.50,
          ),
          mode: ScanMode.raw,
        ),
      );

      expect(belliboltPre.isBlurry, isFalse);
      expect(belliboltPre.hasGlare, isFalse);
      expect(belliboltPre.blMeanLuma, isNotNull);
      expect(belliboltPre.brMeanLuma, isNotNull);
      expect(
        belliboltPre.bottomLeftCorner!.pass1Label,
        belliboltPre.blIsDark! ? 'inverted' : 'raw',
      );

      final cardH = belliboltPre.debugGeometry!.cardHeight;
      final blRect = belliboltPre.debugGeometry!.roiRectsInCard['bottomLeft']!;
      final brRect = belliboltPre.debugGeometry!.roiRectsInCard['bottomRight']!;
      expect(blRect.y / cardH, closeTo(0.85, 0.01));
      expect(brRect.y / cardH, closeTo(0.84, 0.01));

      final skuntankPre = await preprocessor.preprocessCapturedPhoto(
        CapturedPhotoInput(
          jpegBytes: _embedCroppedCardInFrameJpeg(
            '$_fixtureDir/20261203_1044_cropped_card.png',
          ),
          previewAspectRatio: 390 / 844,
          normalizedGuide: const NormalizedRect(
            left: 0.11,
            top: 0.17,
            width: 0.78,
            height: 0.50,
          ),
          mode: ScanMode.raw,
        ),
      );

      expect(skuntankPre.isBlurry, isFalse);
      expect(skuntankPre.hasGlare, isFalse);
      expect(skuntankPre.blIsDark, isTrue);
      expect(belliboltPre.blMeanLuma!, greaterThan(skuntankPre.blMeanLuma!));
      expect(skuntankPre.bottomLeftCorner!.pass1Label, 'inverted');
      expect(skuntankPre.bottomLeftCorner!.pass2Label, 'hollow_erode');
      expect(skuntankPre.bottomLeftCorner!.pass3Label, 'clahe_raw');
    });

    test('20261203_1042 Raichu & Alolan Raichu-GX: parses merged line "BASIC) Raichu&AolanRaichuX P2604" + TAG TEAM', () {
      final top = TopStripParser.parse(const [
        OcrTextBlock(
          text: 'BASIC) Raichu&AolanRaichuX P2604',
          left: 0.07,
          top: 0.38,
          width: 0.87,
          height: 0.25,
        ),
        OcrTextBlock(
          text: 'TAG TEAM',
          left: 0.08,
          top: 0.67,
          width: 0.30,
          height: 0.13,
        ),
      ]);

      expect(top.cardName, 'Raichu & Alolan Raichu-GX');
      expect(top.hp, 260);
      expect(
        top.repairs,
        containsAll(['alolan_ocr_repair', 'inferred_tag_team_gx']),
      );

      expect(
        CollectorNumberParser.parse('241/236 Knocked Out.')?.formatted,
        '241/236',
      );
    });

    test('20261203_1043 Bellibolt ex: ignores STASED/STASEU badge, parses WP 280 4 / N.2804, and extracts PAL 237/193', () {
      final top = TopStripParser.parse(const [
        OcrTextBlock(
          text: 'STASED',
          left: 0.05,
          top: 0.45,
          width: 0.11,
          height: 0.08,
        ),
        OcrTextBlock(
          text: 'BellibolteX',
          left: 0.20,
          top: 0.44,
          width: 0.33,
          height: 0.19,
        ),
        OcrTextBlock(
          text: 'Evolves from Tadbulb',
          left: 0.20,
          top: 0.69,
          width: 0.22,
          height: 0.08,
        ),
        OcrTextBlock(
          text: 'WP 280 4',
          left: 0.67,
          top: 0.40,
          width: 0.24,
          height: 0.28,
        ),
      ]);

      expect(top.cardName, 'Bellibolt ex');
      expect(top.hp, 280);
      expect(HpParser.parse('N.2804'), 280);

      // Even if STASEU appears in a block larger than or alone before name, it is ignored.
      final staseuOnly = TopStripParser.parse(const [
        OcrTextBlock(
          text: 'STASEU',
          left: 0.06,
          top: 0.09,
          width: 0.11,
          height: 0.30,
        ),
        OcrTextBlock(
          text: 'Bellibolt ex',
          left: 0.21,
          top: 0.09,
          width: 0.28,
          height: 0.20,
        ),
      ]);
      expect(staseuOnly.cardName, 'Bellibolt ex');

      const bottomText = 'Iflus. PLANETA Yomashito PAL EN 237/193 Is Knocked Oi';
      expect(CollectorNumberParser.parse(bottomText)?.formatted, '237/193');
      expect(
        CollectorNumberParser.parseBottomMetadata(bottomText).setCode,
        'PAL',
      );
    });

    test('20261203_1043 Skuntank V dark corner: rejects upside-down 661/901 and falls through to 108/195', () async {
      expect(CollectorNumberParser.parse('odde jnei * 661/901'), isNull);
      expect(CollectorNumberParser.parse('edde jnai O 108/195 *')?.formatted, '108/195');

      final vision = _ReplayVisionEngine((callIdx, _) {
        if (callIdx == 0) {
          return const [
            OcrTextBlock(
              text: 'BASIC',
              left: 0.10,
              top: 0.43,
              width: 0.11,
              height: 0.08,
            ),
            OcrTextBlock(
              text: 'Skuntank',
              left: 0.23,
              top: 0.42,
              width: 0.27,
              height: 0.17,
            ),
            OcrTextBlock(
              text: r'F$210',
              left: 0.73,
              top: 0.45,
              width: 0.17,
              height: 0.20,
            ),
          ];
        }
        if (callIdx == 1) {
          // Simulates 20261203_1043_bottomLeft_pass1_inverted.png upside-down read
          return const [
            OcrTextBlock(
              text: 'odde jnei',
              left: 0.79,
              top: 0.20,
              width: 0.19,
              height: 0.11,
            ),
            OcrTextBlock(
              text: '*',
              left: 0.57,
              top: 0.23,
              width: 0.04,
              height: 0.14,
            ),
            OcrTextBlock(
              text: '661/901',
              left: 0.38,
              top: 0.26,
              width: 0.19,
              height: 0.11,
            ),
          ];
        }
        // Simulates 20261203_1043_bottomLeft_pass2_hollow_erode.png
        return const [
          OcrTextBlock(
            text: 'edde jnai',
            left: 0.79,
            top: 0.20,
            width: 0.19,
            height: 0.11,
          ),
          OcrTextBlock(
            text: 'O 108/195 *',
            left: 0.31,
            top: 0.18,
            width: 0.32,
            height: 0.21,
          ),
        ];
      });

      final outcome = await CardScanPipeline(
        preprocessor: const FramePreprocessor(),
        visionEngine: vision,
      ).processCapturedPhoto(
        CapturedPhotoInput(
          jpegBytes: _embedCroppedCardInFrameJpeg(
            '$_fixtureDir/20261203_1044_cropped_card.png',
          ),
          previewAspectRatio: 390 / 844,
          normalizedGuide: const NormalizedRect(
            left: 0.11,
            top: 0.17,
            width: 0.78,
            height: 0.50,
          ),
          mode: ScanMode.raw,
        ),
      );

      expect(outcome.extractedData.extracted.collectorNumber.value, '108/195');
      expect(outcome.debugMetrics.collectorNumberPass, 'bottomLeft(hollow_erode)');
    });

    test('20261203_1044 Skuntank V: rescues missing hollow V suffix via bottomStrip(raw) when bottomLeft stops on "108/195 * your oppone"', () async {
      final vision = _ReplayVisionEngine((callIdx, _) {
        if (callIdx == 0) {
          // 20261203_1044_topStrip.png
          return const [
            OcrTextBlock(
              text: 'BASIC',
              left: 0.10,
              top: 0.43,
              width: 0.11,
              height: 0.08,
            ),
            OcrTextBlock(
              text: 'Skuntank',
              left: 0.23,
              top: 0.42,
              width: 0.27,
              height: 0.17,
            ),
            OcrTextBlock(
              text: r'F$210',
              left: 0.73,
              top: 0.45,
              width: 0.17,
              height: 0.20,
            ),
          ];
        }
        if (callIdx == 1) {
          // 20261203_1044_bottomLeft_pass1_inverted.png (misses F)
          return const [
            OcrTextBlock(
              text: '108/195 *',
              left: 0.35,
              top: 0.18,
              width: 0.24,
              height: 0.17,
            ),
            OcrTextBlock(
              text: 'your oppone',
              left: 0.76,
              top: 0.05,
              width: 0.23,
              height: 0.24,
            ),
          ];
        }
        if (callIdx == 2) {
          // 20261203_1044_bottomLeft_pass3_clahe_raw.png (regMark F backfill)
          return const [
            OcrTextBlock(
              text: 'F',
              left: 0.26,
              top: 0.14,
              width: 0.07,
              height: 0.14,
            ),
            OcrTextBlock(
              text: '108/195 *',
              left: 0.35,
              top: 0.19,
              width: 0.24,
              height: 0.16,
            ),
            OcrTextBlock(
              text: 'your oppane',
              left: 0.75,
              top: 0.02,
              width: 0.23,
              height: 0.29,
            ),
          ];
        }
        // 20261203_1044_bottomStrip_raw.png
        return const [
          OcrTextBlock(
            text: 'sistance',
            left: 0.34,
            top: 0.00,
            width: 0.08,
            height: 0.06,
          ),
          OcrTextBlock(
            text: '108/195 *',
            left: 0.19,
            top: 0.38,
            width: 0.12,
            height: 0.09,
          ),
          OcrTextBlock(
            text: 'Vrule',
            left: 0.41,
            top: 0.20,
            width: 0.08,
            height: 0.11,
          ),
          OcrTextBlock(
            text: 'When your Pokémon V is Knocked Out',
            left: 0.57,
            top: 0.24,
            width: 0.33,
            height: 0.13,
          ),
          OcrTextBlock(
            text: 'our apponent takes 2 Prise cards.',
            left: 0.40,
            top: 0.36,
            width: 0.30,
            height: 0.09,
          ),
        ];
      });

      final outcome = await CardScanPipeline(
        preprocessor: const FramePreprocessor(),
        visionEngine: vision,
      ).processCapturedPhoto(
        CapturedPhotoInput(
          jpegBytes: _embedCroppedCardInFrameJpeg(
            '$_fixtureDir/20261203_1044_cropped_card.png',
          ),
          previewAspectRatio: 390 / 844,
          normalizedGuide: const NormalizedRect(
            left: 0.11,
            top: 0.17,
            width: 0.78,
            height: 0.50,
          ),
          mode: ScanMode.raw,
        ),
      );

      expect(outcome.extractedData.extracted.cardName.value, 'Skuntank V');
      expect(outcome.extractedData.extracted.cardName.source, 'rule_inferred');
      expect(outcome.extractedData.extracted.hp.value, 210);
      expect(outcome.extractedData.extracted.collectorNumber.value, '108/195');
      expect(outcome.extractedData.extracted.regulationMark.value, 'F');
      expect(
        outcome.debugMetrics.ocrPassSequence,
        [
          'topStrip',
          'bottomLeft(inverted)',
          'bottomLeft(clahe_raw)',
          'bottomStrip(raw)',
        ],
      );
    });

    test('handles Vis / V & / Pekémon OCR variants in rule-box suffix inference', () {
      expect(
        TopStripParser.inferSuffixFromBottomTexts(
          'Skuntank',
          const ['When your Pokémon Vis Knocked Out'],
        )?.name,
        'Skuntank V',
      );
      expect(
        TopStripParser.inferSuffixFromBottomTexts(
          'Skuntank',
          const ['When your Pokémon V & Knacked Out.'],
        )?.name,
        'Skuntank V',
      );
      expect(
        TopStripParser.inferSuffixFromBottomTexts(
          'Bellibolt',
          const ['When your Pekémon eX is Knocked Out'],
        )?.name,
        'Bellibolt ex',
      );
    });

    test('SendAnywhere_069554 Skuntank V: handles "BASIG | SkuntankK) | 2100", Trainer/regional hygiene, and topStrip multi-pass rescue', () async {
      final parsed069554 = TopStripParser.parse(const [
        OcrTextBlock(
          text: 'BASIG',
          left: 0.08,
          top: 0.43,
          width: 0.12,
          height: 0.08,
        ),
        OcrTextBlock(
          text: 'SkuntankK)',
          left: 0.22,
          top: 0.42,
          width: 0.30,
          height: 0.17,
        ),
        OcrTextBlock(
          text: '2100',
          left: 0.72,
          top: 0.44,
          width: 0.18,
          height: 0.20,
        ),
      ]);
      expect(parsed069554.cardName, 'Skuntank');
      expect(parsed069554.hp, 210);
      expect(
        parsed069554.repairs,
        containsAll(['stripped_holo_k_artifact', 'hp_trailing_symbol_zero']),
      );

      final trainerParsed = TopStripParser.parse(const [
        OcrTextBlock(
          text: 'TRAINER',
          left: 0.05,
          top: 0.10,
          width: 0.25,
          height: 0.22,
        ),
        OcrTextBlock(
          text: 'SUPPORTER',
          left: 0.70,
          top: 0.10,
          width: 0.25,
          height: 0.20,
        ),
        OcrTextBlock(
          text: "Boss's Orders",
          left: 0.08,
          top: 0.40,
          width: 0.50,
          height: 0.18,
        ),
      ]);
      expect(trainerParsed.cardName, "Boss's Orders");

      final regionalParsed = TopStripParser.parse(const [
        OcrTextBlock(
          text: 'GalarianMoltresV',
          left: 0.15,
          top: 0.35,
          width: 0.50,
          height: 0.22,
        ),
      ]);
      expect(regionalParsed.cardName, 'Galarian Moltres V');

      // Multi-pass topStrip rescue when topStrip(raw) misses cardName on dark card.
      final rescueVision = _ReplayVisionEngine((callIdx, _) {
        if (callIdx == 0) {
          return const []; // topStrip(raw) misses completely
        }
        if (callIdx == 1) {
          return const [
            OcrTextBlock(
              text: 'F 108/195 *',
              left: 0.20,
              top: 0.20,
              width: 0.40,
              height: 0.20,
            ),
          ];
        }
        return const [
          OcrTextBlock(
            text: 'Skuntank V',
            left: 0.20,
            top: 0.40,
            width: 0.40,
            height: 0.20,
          ),
          OcrTextBlock(
            text: 'HP 210',
            left: 0.72,
            top: 0.40,
            width: 0.18,
            height: 0.20,
          ),
        ];
      });

      final rescueOutcome = await CardScanPipeline(
        preprocessor: const FramePreprocessor(),
        visionEngine: rescueVision,
      ).processCapturedPhoto(
        CapturedPhotoInput(
          jpegBytes: _embedCroppedCardInFrameJpeg(
            '$_fixtureDir/20261203_1044_cropped_card.png',
          ),
          previewAspectRatio: 390 / 844,
          normalizedGuide: const NormalizedRect(
            left: 0.11,
            top: 0.17,
            width: 0.78,
            height: 0.50,
          ),
          mode: ScanMode.raw,
        ),
      );
      expect(rescueOutcome.extractedData.extracted.cardName.value, 'Skuntank V');
      expect(rescueOutcome.extractedData.extracted.hp.value, 210);
      expect(
        rescueOutcome.debugMetrics.ocrPassSequence,
        contains('topStrip(clahe)'),
      );
    });

    test('SendAnywhere_069554 smaller card contour (~0.29 area fraction) auto-crops instead of falling back', () async {
      // Simulate a card occupying ~72% of the guide (area fraction ~0.29 in searchRect)
      // matching #1:a=0.29/ar=0.63/v=8 observed in Screenshot_2026-12-03-12-14-02-706.
      const frameW = 1080;
      const frameH = 1920;
      final bytes = Uint8List(frameW * frameH)..fillRange(0, frameW * frameH, 28);

      final guide = FramePreprocessor.computePreviewToFrameCropRect(
        frameWidth: frameW,
        frameHeight: frameH,
        previewAspectRatio: 390 / 844,
        guide: const NormalizedRect(
          left: 0.11,
          top: 0.17,
          width: 0.78,
          height: 0.50,
        ),
        paddingNormalized: 0.0,
      );
      final smallW = (guide.width * 0.58).round();
      final smallH = (smallW / 0.65).round();
      final smallX = guide.x + (guide.width - smallW) ~/ 2;
      final smallY = guide.y + (guide.height - smallH) ~/ 2;

      for (var r = smallY; r < smallY + smallH; r++) {
        for (var c = smallX; c < smallX + smallW; c++) {
          final isBorder = r < smallY + 10 ||
              r >= smallY + smallH - 10 ||
              c < smallX + 10 ||
              c >= smallX + smallW - 10;
          final texture = ((r ~/ 6 + c ~/ 6) % 2 == 0) ? 180 : 210;
          bytes[r * frameW + c] = isBorder ? 240 : texture;
        }
      }

      final gray = cv.Mat.fromList(frameH, frameW, cv.MatType.CV_8UC1, bytes);
      final bgr = cv.cvtColor(gray, cv.COLOR_GRAY2BGR);
      late final Uint8List frameJpg;
      try {
        final (ok, jpg) = cv.imencode('.jpg', bgr);
        expect(ok, isTrue);
        frameJpg = jpg;
      } finally {
        bgr.dispose();
        gray.dispose();
      }

      final pre = await const FramePreprocessor().preprocessCapturedPhoto(
        CapturedPhotoInput(
          jpegBytes: frameJpg,
          previewAspectRatio: 390 / 844,
          normalizedGuide: const NormalizedRect(
            left: 0.11,
            top: 0.17,
            width: 0.78,
            height: 0.50,
          ),
          mode: ScanMode.raw,
        ),
      );
      expect(pre.cardAutoCropped, isTrue);
      expect(pre.autoCropStrategy, 'canny');
      expect(pre.autoCropAreaFraction, inInclusiveRange(0.20, 0.35));
    });

    test('SendAnywhere_938634 Skuntank V on textured wood auto-crops via Lab Otsu, keeps fallback strictly inside guideRect, and parses "EASIIG | SkuntankS -2100"', () async {
      final parsed938634 = TopStripParser.parse(const [
        OcrTextBlock(
          text: 'EASIIG',
          left: 0.08,
          top: 0.43,
          width: 0.14,
          height: 0.08,
        ),
        OcrTextBlock(
          text: 'SkuntankS -2100',
          left: 0.22,
          top: 0.42,
          width: 0.65,
          height: 0.17,
        ),
      ]);
      expect(parsed938634.cardName, 'Skuntank');
      expect(parsed938634.hp, 210);
      expect(
        parsed938634.repairs,
        containsAll(['stripped_holo_k_artifact', 'split_trailing_hp', 'hp_trailing_symbol_zero']),
      );

      // Embed 20261203_1224_cropped_card.png inside guideRect -> Lab b* Otsu locks onto the card itself.
      final pre = await const FramePreprocessor().preprocessCapturedPhoto(
        CapturedPhotoInput(
          jpegBytes: _embedCroppedCardInFrameJpeg(
            'test/scanner/fixtures/sendanywhere_938634/20261203_1224_cropped_card.png',
          ),
          previewAspectRatio: 390 / 844,
          normalizedGuide: const NormalizedRect(
            left: 0.11,
            top: 0.17,
            width: 0.78,
            height: 0.50,
          ),
          mode: ScanMode.raw,
        ),
      );

      expect(pre.cardAutoCropped, isTrue);
      expect(pre.autoCropStrategy, 'lab_b_otsu_inv');
      expect(pre.blIsDark, isTrue);
      expect(
        pre.debugGeometry!.fallbackRect.x,
        pre.debugGeometry!.guideRect.x,
      );
      expect(
        pre.debugGeometry!.fallbackRect.y,
        pre.debugGeometry!.guideRect.y,
      );
      expect(
        pre.debugGeometry!.fallbackRect.width,
        pre.debugGeometry!.guideRect.width,
      );
      expect(
        pre.debugGeometry!.fallbackRect.height,
        pre.debugGeometry!.guideRect.height,
      );
    });
  });
}
