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
import 'package:grail_ocr/src/features/scanner/domain/services/scan_consensus_tracker.dart';

void main() {
  group('OcrCoordinateNormalizer', () {
    test('converts Apple Vision bottom-left origin to top-left [0, 1]', () {
      // Apple Vision box at bottom-left y=0.10, height=0.20 -> top = 1 - 0.10 - 0.20 = 0.70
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
    test('ignores small stage headers and picks largest-height name in left zone', () {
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
    });

    test('keeps spatial separation so right-zone HP text is not picked as card name', () {
      final blocks = [
        const OcrTextBlock(
          text: 'BASIC',
          left: 0.05,
          top: 0.05,
          width: 0.15,
          height: 0.14,
        ),
        const OcrTextBlock(
          text: 'Pikachu',
          left: 0.18,
          top: 0.24,
          width: 0.30,
          height: 0.38,
        ),
        const OcrTextBlock(
          text: 'HP 60',
          left: 0.74,
          top: 0.18,
          width: 0.20,
          height: 0.55,
        ),
      ];

      final parsed = TopStripParser.parse(blocks);
      expect(parsed.cardName, 'Pikachu');
      expect(parsed.hp, 60);
    });
  });

  group('HpParser', () {
    test('repairs OCR digit confusions and enforces 10..400 divisible by 10', () {
      expect(HpParser.parse('HP 28O'), 280);
      expect(HpParser.parse('33O HP'), 330);
      expect(HpParser.parse('HP l2O'), 120);
      expect(HpParser.parse('HP 285'), isNull);
      expect(HpParser.parse('HP 0'), isNull);
      expect(HpParser.parse('HP 999'), isNull);
      expect(HpParser.parse('HP 410'), isNull);
    });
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
      expect(gg.numerator, 'GG36');
      expect(gg.denominator, 70);

      final tg = CollectorNumberParser.parse('TG05/TG30');
      expect(tg, isNotNull);
      expect(tg!.formatted, 'TG05/TG30');
      expect(tg.numerator, 'TG05');
      expect(tg.denominator, 30);

      final sv = CollectorNumberParser.parse('SV044/SV122');
      expect(sv, isNotNull);
      expect(sv!.formatted, 'SV044/SV122');
      expect(sv.numerator, 'SV044');
      expect(sv.denominator, 122);

      final rc = CollectorNumberParser.parse('RC01/RC32');
      expect(rc, isNotNull);
      expect(rc!.formatted, 'RC01/RC32');
      expect(rc.numerator, 'RC01');
      expect(rc.denominator, 32);

      final swsh = CollectorNumberParser.parse('SWSH 123');
      expect(swsh, isNotNull);
      expect(swsh!.formatted, 'SWSH123');
      expect(swsh.numerator, 'SWSH123');

      final svp = CollectorNumberParser.parse('SVP EN 044');
      expect(svp, isNotNull);
      expect(svp!.formatted, 'SVP 044');
      expect(svp.numerator, '44');
      expect(svp.setCodeHint, 'SVP');

      final sm = CollectorNumberParser.parse('SM210');
      expect(sm, isNotNull);
      expect(sm!.formatted, 'SM210');

      final reversedDenom = CollectorNumberParser.parse('198/19I');
      expect(reversedDenom, isNotNull);
      expect(reversedDenom!.formatted, '198/191');
      expect(reversedDenom.denominator, 191);
    });

    test('extracts setCode and regulationMark excluding EN/JP', () {
      final meta = CollectorNumberParser.parseBottomMetadata('G OBF EN 125/197');
      expect(meta.regulationMark, 'G');
      expect(meta.setCode, 'OBF');

      final jpMeta = CollectorNumberParser.parseBottomMetadata('H SV2A JP 165/165');
      expect(jpMeta.regulationMark, 'H');
      expect(jpMeta.setCode, 'SV2A');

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
      expect(parsed.setLine, '2023 POKEMON OBF EN');
      expect(parsed.cardName, 'CHARIZARD EX');
      expect(parsed.collectorNumber?.formatted, '125');
    });

    test('parses CGC and BGS labels from zones', () {
      const cgcBlocks = [
        OcrTextBlock(text: 'CGC', left: 0.05, top: 0.05, width: 0.18, height: 0.12),
        OcrTextBlock(text: '2023 POKEMON CRZ EN', left: 0.05, top: 0.22, width: 0.58, height: 0.12),
        OcrTextBlock(text: 'ENTEI V #GG36', left: 0.05, top: 0.44, width: 0.52, height: 0.14),
        OcrTextBlock(text: 'PRISTINE 10', left: 0.70, top: 0.38, width: 0.25, height: 0.22),
        OcrTextBlock(text: '1401002345', left: 0.05, top: 0.72, width: 0.35, height: 0.12),
      ];
      final cgc = SlabLabelParser.parseBlocks(cgcBlocks);
      expect(cgc.grader, 'CGC');
      expect(cgc.grade, 'PRISTINE 10');
      expect(cgc.certNumber, '1401002345');
      expect(cgc.certFromBarcode, isFalse);
      expect(cgc.collectorNumber?.formatted, 'GG36');

      const bgsBlocks = [
        OcrTextBlock(text: 'BGS', left: 0.05, top: 0.05, width: 0.18, height: 0.12),
        OcrTextBlock(text: '1999 POKEMON BASE', left: 0.05, top: 0.22, width: 0.55, height: 0.12),
        OcrTextBlock(text: 'CHARIZARD #4/102', left: 0.05, top: 0.44, width: 0.58, height: 0.16),
        OcrTextBlock(text: '9.5', left: 0.75, top: 0.40, width: 0.18, height: 0.20),
      ];
      final bgs = SlabLabelParser.parseBlocks(
        bgsBlocks,
        barcodeValue: 'https://www.beckett.com/grading/card-lookup/0012349999',
      );
      expect(bgs.grader, 'BGS');
      expect(bgs.grade, '9.5');
      expect(bgs.certNumber, '0012349999');
      expect(bgs.certFromBarcode, isTrue);
      expect(bgs.releaseYear, 1999);
      expect(bgs.collectorNumber?.formatted, '4/102');
    });
  });

  group('ScanConsensusTracker & ExtractedCardData', () {
    FrameExtractionResult makeRawFrame({
      required String name,
      required String number,
      double sharpness = 120.0,
      Uint8List? jpeg,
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
        croppedCardJpegBytes: jpeg,
      );
    }

    test('locks on 2 consecutive sharp frames and retains sharpest JPEG', () {
      final tracker = ScanConsensusTracker();
      final jpeg1 = Uint8List.fromList([1, 2, 3]);
      final jpeg2 = Uint8List.fromList([4, 5, 6]);

      final d1 = tracker.recordFrame(
        makeRawFrame(
          name: 'Charizard ex',
          number: '199/165',
          sharpness: 180.0,
          jpeg: jpeg1,
        ),
      );
      expect(d1.isLocked, isFalse);

      final d2 = tracker.recordFrame(
        makeRawFrame(
          name: 'Charizard ex',
          number: '199/165',
          sharpness: 135.0,
          jpeg: jpeg2,
        ),
      );
      expect(d2.isLocked, isTrue);
      expect(d2.sharpestCroppedCardJpegBytes, jpeg1);
      expect(d2.extractedData.readyForValidation, isTrue);
      expect(d2.extractedData.extracted.cardName.value, 'Charizard ex');
      expect(d2.extractedData.extracted.collectorNumber.value, '199/165');
    });

    test('resolves character-by-character majority voting on same-length numbers', () {
      final tracker = ScanConsensusTracker();
      // Every frame has 1 single-char OCR slip at a different index so no
      // exact string repeats, yet char-by-char majority resolves "199/165".
      tracker.recordFrame(makeRawFrame(name: 'Charizard ex', number: '199/16S'));
      tracker.recordFrame(makeRawFrame(name: 'Gholdengo', number: '19S/165'));
      tracker.recordFrame(makeRawFrame(name: 'Charizard ex', number: 'I99/165'));
      final d4 = tracker.recordFrame(
        makeRawFrame(name: 'Charizard ex', number: '199/l65'),
      );

      expect(d4.isLocked, isTrue);
      expect(d4.extractedData.extracted.collectorNumber.value, '199/165');
      expect(d4.extractedData.extracted.cardName.value, 'Charizard ex');
    });

    test('rejects noisy unstabilized frames', () {
      final tracker = ScanConsensusTracker();
      final noisyFrames = [
        makeRawFrame(name: 'Pikachu', number: '025/198'),
        makeRawFrame(name: 'Raichu', number: '026/198'),
        makeRawFrame(name: 'Charmander', number: '004/198'),
        makeRawFrame(name: 'Squirtle', number: '007/198'),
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

      final extracted = json['extracted']! as Map<String, Object?>;
      expect((extracted['cardName']! as Map<String, Object?>)['value'], 'CHARIZARD EX');
      expect((extracted['collectorNumber']! as Map<String, Object?>)['votes'], 3);

      final graded = json['graded']! as Map<String, Object?>;
      expect(graded['certSource'], 'barcode');
      expect(graded['releaseYear'], 2023);
    });
  });

  group('FramePreprocessor', () {
    test('encodes PNG payloads >= 32x32 and enforces glare gate', () async {
      const w = 1080;
      const h = 1920;
      final y = Uint8List(w * h);
      final u = Uint8List((w ~/ 2) * (h ~/ 2))..fillRange(0, (w ~/ 2) * (h ~/ 2), 128);
      final v = Uint8List((w ~/ 2) * (h ~/ 2))..fillRange(0, (w ~/ 2) * (h ~/ 2), 128);

      for (var r = 0; r < h; r++) {
        for (var c = 0; c < w; c++) {
          y[r * w + c] = ((r ~/ 4 + c ~/ 4) % 2 == 0) ? 40 : 180;
        }
      }

      const preprocessor = FramePreprocessor();
      final result = await preprocessor.process(
        RawFrameInput(
          planes: [y, u, v],
          bytesPerRow: const [w, w ~/ 2, w ~/ 2],
          bytesPerPixel: const [1, 1, 1],
          width: w,
          height: h,
          format: RawImageFormat.yuv420,
          sensorOrientation: 90,
          previewAspectRatio: 390 / 844,
          normalizedGuide: const NormalizedRect(
            left: 0.11,
            top: 0.17,
            width: 0.78,
            height: 0.50,
          ),
          mode: ScanMode.raw,
          encodePngForVision: true,
        ),
      );

      expect(result.isBlurry, isFalse);
      expect(result.isGlared, isFalse);
      expect(result.topStrip?.encodedPngBytes, isNotEmpty);
      expect(result.topStrip!.width, greaterThanOrEqualTo(32));
      expect(result.topStrip!.height, greaterThanOrEqualTo(32));
      expect(result.bottomLeftTriPass?.rawGray.encodedPngBytes, isNotEmpty);
      expect(result.croppedCardJpegBytes, isNotEmpty);

      // Blow out luminance (> 245) across frame to trigger glare gate.
      final glaredY = Uint8List(w * h);
      for (var r = 0; r < h; r++) {
        for (var c = 0; c < w; c++) {
          glaredY[r * w + c] = ((r + c) % 3 == 0) ? 200 : 255;
        }
      }
      final glareResult = await preprocessor.process(
        RawFrameInput(
          planes: [glaredY, u, v],
          bytesPerRow: const [w, w ~/ 2, w ~/ 2],
          bytesPerPixel: const [1, 1, 1],
          width: w,
          height: h,
          format: RawImageFormat.yuv420,
          sensorOrientation: 90,
          previewAspectRatio: 390 / 844,
          normalizedGuide: const NormalizedRect(
            left: 0.11,
            top: 0.17,
            width: 0.78,
            height: 0.50,
          ),
          mode: ScanMode.raw,
          encodePngForVision: true,
        ),
      );
      expect(glareResult.isGlared, isTrue);
      expect(glareResult.glareRatio, greaterThan(0.14));
    });
  });
}
