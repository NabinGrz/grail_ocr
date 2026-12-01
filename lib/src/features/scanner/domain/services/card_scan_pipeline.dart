import 'dart:typed_data';

import '../../data/vision/frame_preprocessor.dart';
import '../entities/ocr_text_block.dart';
import '../entities/parsed_ocr_data.dart';
import '../entities/scan_mode.dart';
import '../entities/scanner_debug_metrics.dart';
import '../parsers/collector_number_parser.dart';
import '../parsers/slab_label_parser.dart';
import '../parsers/top_strip_parser.dart';
import '../services/on_device_vision_engine.dart';

class FrameExtractionResult {
  const FrameExtractionResult({
    required this.mode,
    required this.sharpnessScore,
    required this.glareRatio,
    this.cardName,
    this.collectorNumber,
    this.setCode,
    this.regulationMark,
    this.hp,
    this.grader,
    this.grade,
    this.certNumber,
    this.certFromBarcode = false,
    this.releaseYear,
    this.setLine,
    this.rawLines = const [],
    this.croppedCard,
  });

  final ScanMode mode;
  final double sharpnessScore;
  final double glareRatio;
  final String? cardName;
  final String? collectorNumber;
  final String? setCode;
  final String? regulationMark;
  final int? hp;
  final String? grader;
  final String? grade;
  final String? certNumber;
  final bool certFromBarcode;
  final int? releaseYear;
  final String? setLine;
  final List<String> rawLines;
  final CroppedCardSnapshot? croppedCard;
}

class DebugFrameArtifacts {
  const DebugFrameArtifacts({
    required this.croppedCard,
    required this.roiPngs,
  });

  final CroppedCardSnapshot? croppedCard;
  final Map<String, Uint8List> roiPngs;
}

class PipelineFrameOutcome {
  const PipelineFrameOutcome({
    required this.extractionResult,
    required this.debugMetrics,
    this.nonBlockingHint,
    this.debugArtifacts,
  });

  final FrameExtractionResult? extractionResult;
  final ScannerDebugMetrics debugMetrics;
  final String? nonBlockingHint;
  final DebugFrameArtifacts? debugArtifacts;
}

class CardScanPipeline {
  const CardScanPipeline({
    required this._preprocessor,
    required this._visionEngine,
  });

  final FramePreprocessor _preprocessor;
  final OnDeviceVisionEngine _visionEngine;

  Future<PipelineFrameOutcome> processFrame(RawFrameInput input) async {
    final stopwatch = Stopwatch()..start();

    final preprocessed = await _preprocessor.process(input);
    if (preprocessed.isBlurry) {
      stopwatch.stop();
      return PipelineFrameOutcome(
        extractionResult: null,
        debugMetrics: ScannerDebugMetrics(
          sharpnessScore: preprocessed.sharpnessScore,
          glareRatio: preprocessed.glareRatio,
          rejectedByBlurGate: true,
          latencyMs: stopwatch.elapsedMilliseconds,
          statusNote:
              'REJECTED: BLUR (${preprocessed.sharpnessScore.toStringAsFixed(1)} < ${input.sharpnessThreshold})',
        ),
      );
    }

    if (preprocessed.isGlared) {
      stopwatch.stop();
      return PipelineFrameOutcome(
        extractionResult: null,
        nonBlockingHint: 'Tilt card slightly to reduce glare',
        debugMetrics: ScannerDebugMetrics(
          sharpnessScore: preprocessed.sharpnessScore,
          glareRatio: preprocessed.glareRatio,
          rejectedByGlareGate: true,
          latencyMs: stopwatch.elapsedMilliseconds,
          statusNote:
              'REJECTED: GLARE (${(preprocessed.glareRatio * 100).toStringAsFixed(1)}% > ${(input.glareThreshold * 100).toStringAsFixed(0)}%)',
        ),
      );
    }

    if (input.mode == ScanMode.graded) {
      return _processGradedFrame(
        preprocessed: preprocessed,
        stopwatch: stopwatch,
      );
    }
    return _processRawFrame(
      preprocessed: preprocessed,
      stopwatch: stopwatch,
    );
  }

  Future<PipelineFrameOutcome> _processRawFrame({
    required PreprocessedFrameResult preprocessed,
    required Stopwatch stopwatch,
  }) async {
    final topPayload = preprocessed.topStrip!;
    final bottomTriPass = preprocessed.bottomStripTriPass!;

    // Pass 1: Run topStrip OCR and bottomStrip rawGray OCR concurrently (2 calls total).
    final initialResults = await Future.wait([
      _visionEngine.recognizeText(topPayload),
      _visionEngine.recognizeText(bottomTriPass.rawGray),
    ]);

    final topBlocks = initialResults[0];
    final pass1Blocks = initialResults[1];
    final topData = TopStripParser.parse(topBlocks);

    final roiTexts = <String, String>{
      'topStrip': topBlocks.map((b) => b.text).join(' | '),
    };
    final rawLines = <String>[
      ...topBlocks.map((b) => b.text),
    ];

    final pass1Text = pass1Blocks.map((b) => b.text).join(' ').trim();
    roiTexts['bottomStrip(raw)'] = pass1Text;
    for (final b in pass1Blocks) {
      rawLines.add(b.text);
    }

    var numberMatch = CollectorNumberParser.parse(pass1Text);
    var activePass = 'raw';
    var bottomMetaText = pass1Text;

    // Pass 2 & conditional Pass 3 only if Pass 1 failed to parse a collector number.
    if (numberMatch == null) {
      final remainingPasses = <(String name, VisionImagePayload payload)>[
        if (bottomTriPass.meanLuminance < kDarkRoiMeanLuminanceThreshold &&
            bottomTriPass.inverted != null) ...[
          ('inverted', bottomTriPass.inverted!),
          ('clahe', bottomTriPass.clahe),
        ] else ...[
          ('clahe', bottomTriPass.clahe),
          if (bottomTriPass.inverted != null)
            ('inverted', bottomTriPass.inverted!),
        ],
      ];

      for (final (passName, payload) in remainingPasses) {
        activePass = passName;
        final blocks = await _visionEngine.recognizeText(payload);
        final joined = blocks.map((b) => b.text).join(' ').trim();
        roiTexts['bottomStrip($passName)'] = joined;
        for (final b in blocks) {
          rawLines.add(b.text);
        }
        if (joined.isNotEmpty) {
          bottomMetaText = '$bottomMetaText $joined'.trim();
        }
        numberMatch = CollectorNumberParser.parse(joined);
        if (numberMatch != null) {
          break;
        }
      }
    }

    final bottomMeta = CollectorNumberParser.parseBottomMetadata(bottomMetaText);
    final setCode = numberMatch?.setCodeHint ?? bottomMeta.setCode;

    stopwatch.stop();
    final extraction = FrameExtractionResult(
      mode: ScanMode.raw,
      sharpnessScore: preprocessed.sharpnessScore,
      glareRatio: preprocessed.glareRatio,
      cardName: topData.cardName,
      collectorNumber: numberMatch?.formatted,
      setCode: setCode,
      regulationMark: bottomMeta.regulationMark,
      hp: topData.hp,
      rawLines: rawLines,
      croppedCard: preprocessed.croppedCard,
    );

    final debugRoiPngs = <String, Uint8List>{
      if (topPayload.encodedPngBytes != null)
        'top_strip.png': topPayload.encodedPngBytes!,
      if (bottomTriPass.rawGray.encodedPngBytes != null)
        'bottom_strip_raw.png': bottomTriPass.rawGray.encodedPngBytes!,
      if (bottomTriPass.clahe.encodedPngBytes != null)
        'bottom_strip_clahe.png': bottomTriPass.clahe.encodedPngBytes!,
      if (bottomTriPass.inverted?.encodedPngBytes != null)
        'bottom_strip_inverted.png': bottomTriPass.inverted!.encodedPngBytes!,
    };

    return PipelineFrameOutcome(
      extractionResult: extraction,
      debugArtifacts: DebugFrameArtifacts(
        croppedCard: preprocessed.croppedCard,
        roiPngs: debugRoiPngs,
      ),
      debugMetrics: ScannerDebugMetrics(
        sharpnessScore: preprocessed.sharpnessScore,
        glareRatio: preprocessed.glareRatio,
        activeBottomPass: activePass,
        roiOcrTexts: roiTexts,
        latencyMs: stopwatch.elapsedMilliseconds,
        statusNote:
            'Name=${topData.cardName ?? "?"} #=${numberMatch?.formatted ?? "?"} HP=${topData.hp ?? "?"}',
      ),
    );
  }

  Future<PipelineFrameOutcome> _processGradedFrame({
    required PreprocessedFrameResult preprocessed,
    required Stopwatch stopwatch,
  }) async {
    final triPass = preprocessed.slabLabelTriPass!;

    final initialResults = await Future.wait<Object>([
      _visionEngine.detectBarcodes(preprocessed.slabBarcodePayload!),
      _visionEngine.recognizeText(triPass.rawGray),
    ]);

    final barcodes = initialResults[0] as List<String>;
    final pass1Blocks = initialResults[1] as List<OcrTextBlock>;
    final primaryBarcode = barcodes.isEmpty ? null : barcodes.first;

    final roiTexts = <String, String>{
      'slabLabel(raw)': pass1Blocks.map((b) => b.text).join(' | '),
    };
    final rawLines = <String>[
      ...pass1Blocks.map((b) => b.text),
    ];

    var bestSlabData = SlabLabelParser.parseBlocks(
      pass1Blocks,
      barcodeValue: primaryBarcode,
    );
    var activePass = 'raw';

    if (!_isGradedComplete(bestSlabData)) {
      final remainingPasses = <(String name, VisionImagePayload payload)>[
        if (triPass.meanLuminance < kDarkRoiMeanLuminanceThreshold &&
            triPass.inverted != null) ...[
          ('inverted', triPass.inverted!),
          ('clahe', triPass.clahe),
        ] else ...[
          ('clahe', triPass.clahe),
          if (triPass.inverted != null) ('inverted', triPass.inverted!),
        ],
      ];

      for (final (passName, payload) in remainingPasses) {
        activePass = passName;
        final blocks = await _visionEngine.recognizeText(payload);
        roiTexts['slabLabel($passName)'] =
            blocks.map((b) => b.text).join(' | ');
        for (final b in blocks) {
          rawLines.add(b.text);
        }

        final parsed = SlabLabelParser.parseBlocks(
          blocks,
          barcodeValue: primaryBarcode,
        );
        if (_slabCompleteness(parsed) > _slabCompleteness(bestSlabData)) {
          bestSlabData = parsed;
        }
        if (_isGradedComplete(parsed)) {
          break;
        }
      }
    }

    stopwatch.stop();
    final extraction = FrameExtractionResult(
      mode: ScanMode.graded,
      sharpnessScore: preprocessed.sharpnessScore,
      glareRatio: preprocessed.glareRatio,
      cardName: bestSlabData.cardName,
      collectorNumber: bestSlabData.collectorNumber?.formatted,
      setCode: bestSlabData.collectorNumber?.setCodeHint,
      grader: bestSlabData.grader,
      grade: bestSlabData.grade,
      certNumber: bestSlabData.certNumber,
      certFromBarcode: bestSlabData.certFromBarcode,
      releaseYear: bestSlabData.releaseYear,
      setLine: bestSlabData.setLine,
      rawLines: rawLines,
      croppedCard: preprocessed.croppedCard,
    );

    final debugRoiPngs = <String, Uint8List>{
      if (triPass.rawGray.encodedPngBytes != null)
        'slab_label_raw.png': triPass.rawGray.encodedPngBytes!,
      if (triPass.clahe.encodedPngBytes != null)
        'slab_label_clahe.png': triPass.clahe.encodedPngBytes!,
      if (triPass.inverted?.encodedPngBytes != null)
        'slab_label_inverted.png': triPass.inverted!.encodedPngBytes!,
    };

    return PipelineFrameOutcome(
      extractionResult: extraction,
      debugArtifacts: DebugFrameArtifacts(
        croppedCard: preprocessed.croppedCard,
        roiPngs: debugRoiPngs,
      ),
      debugMetrics: ScannerDebugMetrics(
        sharpnessScore: preprocessed.sharpnessScore,
        glareRatio: preprocessed.glareRatio,
        activeBottomPass: activePass,
        roiOcrTexts: roiTexts,
        detectedBarcodes: barcodes,
        latencyMs: stopwatch.elapsedMilliseconds,
        statusNote:
            'Grader=${bestSlabData.grader ?? "?"} Grade=${bestSlabData.grade ?? "?"} Cert=${bestSlabData.certNumber ?? "?"}',
      ),
    );
  }

  static bool _isGradedComplete(SlabLabelData data) =>
      data.grader != null &&
      data.grade != null &&
      (data.certNumber != null || data.cardName != null);

  static int _slabCompleteness(SlabLabelData data) {
    var score = 0;
    if (data.grader != null) score++;
    if (data.grade != null) score++;
    if (data.certNumber != null) score++;
    if (data.cardName != null) score++;
    if (data.collectorNumber != null) score++;
    if (data.releaseYear != null) score++;
    return score;
  }
}
