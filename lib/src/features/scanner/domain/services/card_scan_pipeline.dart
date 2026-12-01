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
    this.croppedCardJpegBytes,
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
  final Uint8List? croppedCardJpegBytes;
}

class PipelineFrameOutcome {
  const PipelineFrameOutcome({
    required this.extractionResult,
    required this.debugMetrics,
    this.nonBlockingHint,
    this.debugPngs = const {},
  });

  final FrameExtractionResult? extractionResult;
  final ScannerDebugMetrics debugMetrics;
  final String? nonBlockingHint;
  final Map<String, Uint8List> debugPngs;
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
              'Rejected by blur gate (${preprocessed.sharpnessScore.toStringAsFixed(1)} < ${input.sharpnessThreshold})',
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
              'Rejected by glare gate (${(preprocessed.glareRatio * 100).toStringAsFixed(1)}% > ${(input.glareThreshold * 100).toStringAsFixed(0)}%)',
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
    final topBlocks = await _visionEngine.recognizeText(preprocessed.topStrip!);
    final topData = TopStripParser.parse(topBlocks);

    final roiTexts = <String, String>{
      'topStrip': topBlocks.map((b) => b.text).join(' | '),
    };
    final rawLines = <String>[
      ...topBlocks.map((b) => b.text),
    ];

    final blResult = await _runBottomTriPass(
      triPass: preprocessed.bottomLeftTriPass!,
      roiPrefix: 'bottomLeft',
      roiTexts: roiTexts,
      rawLines: rawLines,
    );

    var numberMatch = blResult.match;
    var activePass = blResult.activePass;
    var bottomMetaText = blResult.collectedText;

    if (numberMatch == null) {
      final brResult = await _runBottomTriPass(
        triPass: preprocessed.bottomRightTriPass!,
        roiPrefix: 'bottomRight',
        roiTexts: roiTexts,
        rawLines: rawLines,
      );
      numberMatch = brResult.match;
      activePass = brResult.activePass ?? activePass;
      if (brResult.collectedText.isNotEmpty) {
        bottomMetaText = '$bottomMetaText ${brResult.collectedText}'.trim();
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
      croppedCardJpegBytes: preprocessed.croppedCardJpegBytes,
    );

    return PipelineFrameOutcome(
      extractionResult: extraction,
      debugPngs: preprocessed.debugPngs,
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

  Future<_BottomPassResult> _runBottomTriPass({
    required TriPassPayload triPass,
    required String roiPrefix,
    required Map<String, String> roiTexts,
    required List<String> rawLines,
  }) async {
    final passes = <(String name, VisionImagePayload payload)>[
      ('raw', triPass.rawGray),
      ('clahe', triPass.clahe),
      if (triPass.inverted != null) ('inverted', triPass.inverted!),
    ];

    final collectedBuffer = StringBuffer();
    String? lastPass;

    for (final (passName, payload) in passes) {
      lastPass = passName;
      final blocks = await _visionEngine.recognizeText(payload);
      final joined = blocks.map((b) => b.text).join(' ').trim();
      roiTexts['$roiPrefix($passName)'] = joined;
      for (final block in blocks) {
        rawLines.add(block.text);
      }
      if (joined.isNotEmpty) {
        collectedBuffer.write(' $joined');
      }

      final match = CollectorNumberParser.parse(joined);
      if (match != null) {
        return _BottomPassResult(
          match: match,
          activePass: passName,
          collectedText: collectedBuffer.toString().trim(),
        );
      }
    }

    return _BottomPassResult(
      match: null,
      activePass: lastPass,
      collectedText: collectedBuffer.toString().trim(),
    );
  }

  Future<PipelineFrameOutcome> _processGradedFrame({
    required PreprocessedFrameResult preprocessed,
    required Stopwatch stopwatch,
  }) async {
    final barcodesFuture =
        _visionEngine.detectBarcodes(preprocessed.slabBarcodePayload!);

    final triPass = preprocessed.slabLabelTriPass!;
    final passes = <(String name, VisionImagePayload payload)>[
      ('raw', triPass.rawGray),
      ('clahe', triPass.clahe),
      if (triPass.inverted != null) ('inverted', triPass.inverted!),
    ];

    final roiTexts = <String, String>{};
    final rawLines = <String>[];
    final barcodes = await barcodesFuture;
    final primaryBarcode = barcodes.isEmpty ? null : barcodes.first;

    SlabLabelData? bestSlabData;
    String? activePass;

    for (final (passName, payload) in passes) {
      activePass = passName;
      final blocks = await _visionEngine.recognizeText(payload);
      roiTexts['slabLabel($passName)'] = blocks.map((b) => b.text).join(' | ');
      for (final b in blocks) {
        rawLines.add(b.text);
      }

      final parsed = SlabLabelParser.parseBlocks(
        blocks,
        barcodeValue: primaryBarcode,
      );
      if (bestSlabData == null || _slabCompleteness(parsed) > _slabCompleteness(bestSlabData)) {
        bestSlabData = parsed;
      }

      if (parsed.grader != null &&
          parsed.grade != null &&
          (parsed.certNumber != null || parsed.cardName != null)) {
        break;
      }
    }

    final slabData = bestSlabData ??
        SlabLabelParser.parseBlocks(
          const <OcrTextBlock>[],
          barcodeValue: primaryBarcode,
        );

    stopwatch.stop();
    final extraction = FrameExtractionResult(
      mode: ScanMode.graded,
      sharpnessScore: preprocessed.sharpnessScore,
      glareRatio: preprocessed.glareRatio,
      cardName: slabData.cardName,
      collectorNumber: slabData.collectorNumber?.formatted,
      setCode: slabData.collectorNumber?.setCodeHint,
      grader: slabData.grader,
      grade: slabData.grade,
      certNumber: slabData.certNumber,
      certFromBarcode: slabData.certFromBarcode,
      releaseYear: slabData.releaseYear,
      setLine: slabData.setLine,
      rawLines: rawLines,
      croppedCardJpegBytes: preprocessed.croppedCardJpegBytes,
    );

    return PipelineFrameOutcome(
      extractionResult: extraction,
      debugPngs: preprocessed.debugPngs,
      debugMetrics: ScannerDebugMetrics(
        sharpnessScore: preprocessed.sharpnessScore,
        glareRatio: preprocessed.glareRatio,
        activeBottomPass: activePass,
        roiOcrTexts: roiTexts,
        detectedBarcodes: barcodes,
        latencyMs: stopwatch.elapsedMilliseconds,
        statusNote:
            'Grader=${slabData.grader ?? "?"} Grade=${slabData.grade ?? "?"} Cert=${slabData.certNumber ?? "?"}',
      ),
    );
  }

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

class _BottomPassResult {
  const _BottomPassResult({
    required this.match,
    required this.activePass,
    required this.collectedText,
  });

  final CollectorNumberMatch? match;
  final String? activePass;
  final String collectedText;
}
