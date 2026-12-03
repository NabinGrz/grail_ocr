import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:grail_ocr/src/features/scanner/data/vision/frame_preprocessor.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/ocr_text_block.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/scan_mode.dart';
import 'package:grail_ocr/src/features/scanner/domain/parsers/collector_number_parser.dart';
import 'package:grail_ocr/src/features/scanner/domain/parsers/hp_parser.dart';
import 'package:grail_ocr/src/features/scanner/domain/parsers/slab_label_parser.dart';
import 'package:grail_ocr/src/features/scanner/domain/parsers/top_strip_parser.dart';
import 'package:grail_ocr/src/features/scanner/domain/services/card_scan_pipeline.dart';
import 'package:grail_ocr/src/features/scanner/domain/services/on_device_vision_engine.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

void main() {
  group('Phase 4 Regression Corpus — CollectorNumberParser (4A)', () {
    test('Skuntank V bottomLeft: recovers 108/195 from "0108 195 * yur oppan" without guessing F from 0', () {
      const input = '0108 195 * yur oppan';
      final match = CollectorNumberParser.parse(input);

      expect(match, isNotNull);
      expect(match!.formatted, '108/195');
      expect(match.numerator, '108');
      expect(match.denominator, 195);
      expect(match.regulationMarkHint, isNull);
      expect(
        match.repairs,
        containsAll(['fused_leading_junk', 'slashless_cue_fallback']),
      );
    });

    test('Bellibolt ex bottomLeft: recovers 237/193 from "tlus. PLANETA Yomashito G PALM 237/ 193 is Kaocked"', () {
      const input = 'tlus. PLANETA Yomashito G PALM 237/ 193 is Kaocked';
      final match = CollectorNumberParser.parse(input);

      expect(match, isNotNull);
      expect(match!.formatted, '237/193');
      expect(match.numerator, '237');
      expect(match.denominator, 193);
      expect(match.repairs, contains('spaced_slash'));
    });

    test('Raichu & Alolan Raichu-GX bottomLeft: recovers 241/236 from Sun & Moon string', () {
      const input = 'lys. Conceptlob S 241/236 * TAG Kaecked Out.';
      final match = CollectorNumberParser.parse(input);

      expect(match, isNotNull);
      expect(match!.formatted, '241/236');
      expect(match.numerator, '241');
      expect(match.denominator, 236);
    });

    test(
      'supports additional cued slashless and fused leading junk variants',
      () {
        final cuedF = CollectorNumberParser.parse('F 108 195');
        expect(cuedF?.formatted, '108/195');

        final cuedPal = CollectorNumberParser.parse('G PAL EN 237 193');
        expect(cuedPal?.formatted, '237/193');

        final cuedIllus = CollectorNumberParser.parse('Illus.foo 108 195');
        expect(cuedIllus?.formatted, '108/195');

        final slashedFused = CollectorNumberParser.parse('0108/195 *');
        expect(slashedFused?.formatted, '108/195');
        expect(slashedFused?.numerator, '108');
        expect(slashedFused?.denominator, 195);
        expect(slashedFused?.repairs, contains('fused_leading_junk'));

        final vfAttachedStar = CollectorNumberParser.parse(
          'VF 108 195* yur appand',
        );
        expect(vfAttachedStar, isNotNull);
        expect(vfAttachedStar!.formatted, '108/195');
        expect(vfAttachedStar.numerator, '108');
        expect(vfAttachedStar.denominator, 195);
        expect(vfAttachedStar.regulationMarkHint, isNull);
        expect(vfAttachedStar.repairs, contains('slashless_cue_fallback'));
      },
    );

    test('rejects uncued number pairs, rule-box text only, copyright/damage numbers, and empty strings', () {
      const negativeInputs = <String>[
        '',
        '   \n  ',
        "If your opponent's Active Pokémon is Knocked Out by damage, take 2 more Prize cards.",
        'Draw 2 cards then put 3 damage counters on 1 Benched Pokémon.',
        '20 30',
        '-20 120',
        'x2 -30 100',
        'HP 210 120',
        '©2023 Pokémon 1995',
        '108 195', // No bottom-bar cue present
        '237 193', // No bottom-bar cue present
        '20 195 damage',
        'LV. 40 120',
      ];

      for (final input in negativeInputs) {
        expect(
          CollectorNumberParser.parse(input),
          isNull,
          reason: 'Expected null for negative input: "$input"',
        );
      }
    });
  });

  group('Phase 4 Regression Corpus — Bottom Metadata & Slab Set Code (4B)', () {
    test('Skuntank V rule-box leaks reject YUR and VF set codes and invent no reg mark', () {
      final meta1 = CollectorNumberParser.parseBottomMetadata(
        '0108 195 * yur oppan',
      );
      expect(meta1.setCode, isNull);
      expect(meta1.regulationMark, isNull);

      final meta2 = CollectorNumberParser.parseBottomMetadata(
        'VF 108 195* yur appand',
      );
      expect(meta2.setCode, isNull);
      expect(meta2.regulationMark, isNull);
    });

    test('Bellibolt ex resolves PALM -> PAL and reg mark G', () {
      final meta = CollectorNumberParser.parseBottomMetadata(
        'tlus. PLANETA Yomashito G PALM 237/ 193 is Kaocked',
      );
      expect(meta.setCode, 'PAL');
      expect(meta.regulationMark, 'G');
      expect(meta.repairs, contains('set_code_en_suffix_strip'));

      final cleanPal = CollectorNumberParser.parseBottomMetadata(
        'PAL EN 237/193',
      );
      expect(cleanPal.setCode, 'PAL');
      expect(cleanPal.regulationMark, isNull);

      const knockedPaln = 'tlus. PLANETA Yomashito c PALN 237/193 is Knocked';
      expect(CollectorNumberParser.parse(knockedPaln)?.formatted, '237/193');
      final inferredMeta = CollectorNumberParser.parseBottomMetadata(
        knockedPaln,
      );
      expect(inferredMeta.setCode, 'PAL');
      expect(inferredMeta.regulationMark, 'G');
      expect(
        inferredMeta.repairs,
        containsAll(['set_code_en_suffix_strip', 'inferred_reg_mark_g']),
      );

      final sixBeforeSet = CollectorNumberParser.parseBottomMetadata(
        '6 PALN 237/193',
      );
      expect(sixBeforeSet.setCode, 'PAL');
      expect(sixBeforeSet.regulationMark, 'G');
      expect(sixBeforeSet.repairs, contains('inferred_reg_mark_g'));
    });

    test('Raichu & Alolan Raichu-GX (Sun & Moon) keeps setCode and regulationMark null', () {
      final meta = CollectorNumberParser.parseBottomMetadata(
        'lys. Conceptlob S 241/236 * TAG Kaecked Out.',
      );
      expect(meta.setCode, isNull);
      expect(meta.regulationMark, isNull);
    });

    test('rejects set code and reg mark invention on rule-box-only, artist initials, and empty inputs', () {
      for (final input in [
        '',
        '   ',
        'your opponent takes 2 Prize cards and discards the rest',
        'Illus. J. K. Rowling 241/236',
        'Illus. Sui 241/236',
        'c 237/193',
        'c YUR 237/193',
      ]) {
        final meta = CollectorNumberParser.parseBottomMetadata(input);
        expect(meta.setCode, isNull, reason: 'input: "$input"');
        expect(meta.regulationMark, isNull, reason: 'input: "$input"');
      }
    });

    test('SlabLabelParser extracts setCode from <SET> EN/JP without inventing regulationMark', () {
      final parsed = SlabLabelParser.parseBlocks(const [
        OcrTextBlock(
          text: 'PSA',
          left: 0.72,
          top: 0.08,
          width: 0.20,
          height: 0.14,
        ),
        OcrTextBlock(
          text: '2023 POKEMON PAL EN',
          left: 0.05,
          top: 0.10,
          width: 0.56,
          height: 0.14,
        ),
        OcrTextBlock(
          text: 'BELLIBOLT EX',
          left: 0.05,
          top: 0.30,
          width: 0.50,
          height: 0.16,
        ),
        OcrTextBlock(
          text: '#237',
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
      ], barcodeValue: '84210945');
      expect(parsed.grader, 'PSA');
      expect(parsed.collectorNumber?.formatted, '237');
      expect(parsed.setCode, 'PAL');
    });
  });

  group('Optional Post-4B — Glued 6-Digit Collector Numbers', () {
    test('splits cued glued 6-digit number "108195 * Vrule" -> 108/195', () {
      final match = CollectorNumberParser.parse('108195 * Vrule');
      expect(match, isNotNull);
      expect(match!.formatted, '108/195');
      expect(match.numerator, '108');
      expect(match.denominator, 195);
      expect(match.repairs, contains('glued_six_digit_split'));
    });

    test(
      'rejects glued 6-digit numbers without cue or out-of-range denominator',
      () {
        expect(CollectorNumberParser.parse('108195'), isNull);
        expect(CollectorNumberParser.parse('108090 *'), isNull);
        expect(CollectorNumberParser.parse('400195 *'), isNull);
      },
    );
  });

  group('Phase 4 Regression Corpus — TopStripParser & HpParser (4C)', () {
    test('Raichu & Alolan Raichu merged line with TAG TEAM badge infers -GX and extracts HP 260', () {
      final parsed = TopStripParser.parse(const [
        OcrTextBlock(
          text: 'TAG TEAM',
          left: 0.04,
          top: 0.04,
          width: 0.20,
          height: 0.10,
        ),
        OcrTextBlock(
          text: 'DASIE) Raichu&lolan Raichu 260',
          left: 0.04,
          top: 0.22,
          width: 0.88,
          height: 0.42,
        ),
      ]);

      expect(parsed.cardName, 'Raichu & Alolan Raichu-GX');
      expect(parsed.hp, 260);
      expect(parsed.repairs, contains('inferred_tag_team_gx'));
    });

    test('Raichu&lolan Raichu 260 without TAG TEAM badge does not invent -GX from & alone', () {
      final parsed = TopStripParser.parse(const [
        OcrTextBlock(
          text: 'DASIE) Raichu&lolan Raichu 260',
          left: 0.04,
          top: 0.22,
          width: 0.88,
          height: 0.42,
        ),
      ]);

      expect(parsed.cardName, 'Raichu & Alolan Raichu');
      expect(parsed.hp, 260);
      expect(parsed.repairs, isNot(contains('inferred_tag_team_gx')));
    });

    test('Bellibolt ex topStrip fuzzy-ignores 5TAGE and Svolves rom Tedbulb, repairs BelliboltX -> Bellibolt ex, HP 280', () {
      final parsed = TopStripParser.parse(const [
        OcrTextBlock(
          text: '5TAGE',
          left: 0.04,
          top: 0.05,
          width: 0.14,
          height: 0.12,
        ),
        OcrTextBlock(
          text: 'BelliboltX',
          left: 0.18,
          top: 0.24,
          width: 0.42,
          height: 0.40,
        ),
        OcrTextBlock(
          text: 'Svolves rom Tedbulb',
          left: 0.16,
          top: 0.70,
          width: 0.40,
          height: 0.12,
        ),
        OcrTextBlock(
          text: '280',
          left: 0.76,
          top: 0.22,
          width: 0.16,
          height: 0.36,
        ),
      ]);

      expect(parsed.cardName, 'Bellibolt ex');
      expect(parsed.hp, 280);
    });

    test('Skuntank V topStrip strips 8ASI and previous-block-triggered leading C, separates V, repairs -2100 -> 210', () {
      final parsed = TopStripParser.parse(const [
        OcrTextBlock(
          text: '8ASI',
          left: 0.04,
          top: 0.06,
          width: 0.12,
          height: 0.12,
        ),
        OcrTextBlock(
          text: 'C SkuntankV',
          left: 0.16,
          top: 0.22,
          width: 0.46,
          height: 0.44,
        ),
        OcrTextBlock(
          text: '-2100',
          left: 0.74,
          top: 0.20,
          width: 0.20,
          height: 0.40,
        ),
      ]);

      expect(parsed.cardName, 'Skuntank V');
      expect(parsed.hp, 210);
      expect(parsed.repairs, contains('hp_trailing_symbol_zero'));
    });

    test('bare trailing HP guards handle Porygon2 90 and Pikachu Lv.12 HP 60 accurately', () {
      final porygon = TopStripParser.parse(const [
        OcrTextBlock(
          text: 'Porygon2 90',
          left: 0.10,
          top: 0.22,
          width: 0.80,
          height: 0.40,
        ),
      ]);
      expect(porygon.cardName, 'Porygon2');
      expect(porygon.hp, 90);

      final pikachuLv = TopStripParser.parse(const [
        OcrTextBlock(
          text: 'Pikachu Lv.12 HP 60',
          left: 0.10,
          top: 0.22,
          width: 0.82,
          height: 0.40,
        ),
      ]);
      expect(pikachuLv.cardName, 'Pikachu Lv.12');
      expect(pikachuLv.hp, 60);
    });

    test('Bellibolt ex STAGEI | BelliboltCX | fvolves from Tadbulb | 280 and ex variants', () {
      final parsed = TopStripParser.parse(const [
        OcrTextBlock(
          text: 'STAGEI',
          left: 0.04,
          top: 0.05,
          width: 0.16,
          height: 0.12,
        ),
        OcrTextBlock(
          text: 'BelliboltCX',
          left: 0.18,
          top: 0.24,
          width: 0.44,
          height: 0.40,
        ),
        OcrTextBlock(
          text: 'fvolves from Tadbulb',
          left: 0.16,
          top: 0.70,
          width: 0.42,
          height: 0.12,
        ),
        OcrTextBlock(
          text: '280',
          left: 0.76,
          top: 0.22,
          width: 0.16,
          height: 0.36,
        ),
      ]);
      expect(parsed.cardName, 'Bellibolt ex');
      expect(parsed.hp, 280);

      for (final variant in const [
        'Bellibolt@X',
        'Bellibolt€X',
        'BellibolteX',
        'BelliboltEX',
      ]) {
        final vParsed = TopStripParser.parse([
          OcrTextBlock(
            text: variant,
            left: 0.16,
            top: 0.24,
            width: 0.46,
            height: 0.40,
          ),
        ]);
        expect(vParsed.cardName, 'Bellibolt ex', reason: 'variant: $variant');
      }
    });

    test('Skuntank topStrip "BASUC Skuntank | -210" strips same-block stage prefix cleanly', () {
      final parsed = TopStripParser.parse(const [
        OcrTextBlock(
          text: 'BASUC Skuntank',
          left: 0.06,
          top: 0.22,
          width: 0.56,
          height: 0.42,
        ),
        OcrTextBlock(
          text: '-210',
          left: 0.74,
          top: 0.20,
          width: 0.18,
          height: 0.38,
        ),
      ]);
      expect(parsed.cardName, 'Skuntank');
      expect(parsed.hp, 210);
    });

    test('rule-box suffix inference handles Vrule, Pokémon ex / @X / €X / -EX rules, Knocked Out clauses, and preserves existing suffixes', () {
      final skuntankV = TopStripParser.inferSuffixFromBottomTexts(
        'Skuntank',
        const ['108195 * Vrule'],
      );
      expect(skuntankV?.name, 'Skuntank V');
      expect(skuntankV?.repair, 'inferred_rule_suffix:V');

      for (final ruleText in const [
        'Pokémon ex rule',
        'Pokemon eX rule',
        'Pokémon EX rule',
        'Pokemon CX rule',
        'Pokémon @X rule',
        'Pokémon €X rule',
        'When your Pokémon ex is Knocked Out, take 2 Prize cards.',
        'When your Pokémon @X is Knocked Out, take 2 Prize cards.',
      ]) {
        final inferred = TopStripParser.inferSuffixFromBottomTexts(
          'Bellibolt',
          [ruleText],
        );
        expect(inferred?.name, 'Bellibolt ex', reason: 'ruleText: "$ruleText"');
      }

      final oldEx = TopStripParser.inferSuffixFromBottomTexts(
        'Charizard',
        const ['Pokémon-EX rule: When your Pokémon-EX is Knocked Out...'],
      );
      expect(oldEx?.name, 'Charizard-EX');
      expect(oldEx?.repair, 'inferred_rule_suffix:-EX');

      final oldExKnocked = TopStripParser.inferSuffixFromBottomTexts(
        'Mewtwo',
        const [
          'When your Pokémon-EX is Knocked Out, opponent takes 2 Prize cards',
        ],
      );
      expect(oldExKnocked?.name, 'Mewtwo-EX');

      final vmax = TopStripParser.inferSuffixFromBottomTexts('Umbreon', const [
        'VMAX rule: When your Pokémon VMAX is Knocked Out...',
      ]);
      expect(vmax?.name, 'Umbreon VMAX');

      final vstar = TopStripParser.inferSuffixFromBottomTexts(
        'Giratina',
        const ['VSTAR rule'],
      );
      expect(vstar?.name, 'Giratina VSTAR');

      // Existing suffix must never be overwritten, and no rule text -> null.
      expect(
        TopStripParser.inferSuffixFromBottomTexts('Skuntank V', const [
          'VMAX rule',
        ]),
        isNull,
      );
      expect(
        TopStripParser.inferSuffixFromBottomTexts('Skuntank', const [
          '0108 195 * yur oppan',
        ]),
        isNull,
      );
    });

    test('pipeline sets rule_inferred name source only when HP exists and surfaces inferred_reg_mark_g source', () async {
      final jpeg = _buildBlankJpeg();
      final input = CapturedPhotoInput(
        jpegBytes: jpeg,
        previewAspectRatio: 390 / 844,
        normalizedGuide: const NormalizedRect(
          left: 0.11,
          top: 0.17,
          width: 0.78,
          height: 0.50,
        ),
        mode: ScanMode.raw,
      );

      final withHpVision = _CorpusStubVision((callIdx, _) {
        if (callIdx == 0) {
          return const [
            OcrTextBlock(
              text: 'Skuntank',
              left: 0.1,
              top: 0.2,
              width: 0.4,
              height: 0.4,
            ),
            OcrTextBlock(
              text: '210',
              left: 0.76,
              top: 0.2,
              width: 0.18,
              height: 0.3,
            ),
          ];
        }
        return const [
          OcrTextBlock(
            text: 'tlus. c PALN 237/193 * Vrule',
            left: 0.05,
            top: 0.2,
            width: 0.7,
            height: 0.4,
          ),
        ];
      });

      final outcomeWithHp = await CardScanPipeline(
        preprocessor: const FramePreprocessor(),
        visionEngine: withHpVision,
      ).processCapturedPhoto(input);

      expect(
        outcomeWithHp.extractedData.extracted.cardName.value,
        'Skuntank V',
      );
      expect(
        outcomeWithHp.extractedData.extracted.cardName.source,
        'rule_inferred',
      );
      expect(outcomeWithHp.extractedData.extracted.setCode.value, 'PAL');
      expect(outcomeWithHp.extractedData.extracted.regulationMark.value, 'G');
      expect(
        outcomeWithHp.extractedData.extracted.regulationMark.source,
        'inferred_reg_mark_g',
      );
      expect(
        outcomeWithHp.debugMetrics.parserRepairs,
        containsAll([
          'inferred_rule_suffix:V',
          'inferred_reg_mark_g',
          'set_code_en_suffix_strip',
        ]),
      );

      // Without HP parsed (not confirmed Pokémon), must NOT infer suffix.
      final noHpVision = _CorpusStubVision((callIdx, _) {
        if (callIdx == 0) {
          return const [
            OcrTextBlock(
              text: 'Professor Research',
              left: 0.1,
              top: 0.2,
              width: 0.5,
              height: 0.4,
            ),
          ];
        }
        return const [
          OcrTextBlock(
            text: 'F 108/195 * Vrule',
            left: 0.05,
            top: 0.2,
            width: 0.7,
            height: 0.4,
          ),
        ];
      });

      final outcomeNoHp = await CardScanPipeline(
        preprocessor: const FramePreprocessor(),
        visionEngine: noHpVision,
      ).processCapturedPhoto(input);

      expect(
        outcomeNoHp.extractedData.extracted.cardName.value,
        'Professor Research',
      );
      expect(outcomeNoHp.extractedData.extracted.cardName.source, 'ocr_raw');
    });

    test('negative / false-positive guards preserve M Charizard-EX, N\'s Zoroark ex, Basculin, Calyrex, Onix', () {
      for (final name in const [
        'M Charizard-EX',
        "N's Zoroark ex",
        'Basculin',
        'Calyrex',
        'Onix',
      ]) {
        final parsed = TopStripParser.parse([
          OcrTextBlock(
            text: name,
            left: 0.15,
            top: 0.22,
            width: 0.50,
            height: 0.40,
          ),
        ]);
        expect(parsed.cardName, name, reason: 'Must preserve "$name"');
      }
      expect(HpParser.parse('Skuntank V'), isNull);
      expect(HpParser.parse('   '), isNull);
      expect(TopStripParser.parse(const []).cardName, isNull);
      expect(TopStripParser.parse(const []).hp, isNull);
      expect(ScanMode.raw.name, 'raw');
    });
  });
}

class _CorpusStubVision implements OnDeviceVisionEngine {
  _CorpusStubVision(this.onRecognize);

  final List<OcrTextBlock> Function(int callIndex, VisionImagePayload image)
  onRecognize;
  int _calls = 0;

  @override
  Future<List<String>> detectBarcodes(VisionImagePayload image) async =>
      const [];

  @override
  Future<List<OcrTextBlock>> recognizeText(VisionImagePayload image) async =>
      onRecognize(_calls++, image);

  @override
  Future<void> dispose() async {}
}

Uint8List _buildBlankJpeg() {
  final mat = cv.Mat.zeros(400, 300, cv.MatType.CV_8UC3);
  try {
    final (ok, bytes) = cv.imencode('.jpg', mat);
    if (!ok) {
      throw StateError('Failed to encode blank test JPEG');
    }
    return bytes;
  } finally {
    mat.dispose();
  }
}
