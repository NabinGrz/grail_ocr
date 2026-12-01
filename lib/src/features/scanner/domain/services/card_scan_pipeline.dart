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
    final totalWatch = Stopwatch()..start();
    final prepWatch = Stopwatch()..start();
    final preprocessed = await _preprocessor.process(input);
    prepWatch.stop();
    final prepMs = prepWatch.elapsedMilliseconds;

    if (preprocessed.isBlurry) {
      totalWatch.stop();
      return PipelineFrameOutcome(
        extractionResult: null,
        debugMetrics: ScannerDebugMetrics(
          sharpnessScore: preprocessed.sharpnessScore,
          glareRatio: preprocessed.glareRatio,
          rejectedByBlurGate: true,
          prepMs: prepMs,
          ocrMs: 0,
          ocrPasses: 0,
          latencyMs: totalWatch.elapsedMilliseconds,
          statusNote:
              'REJECTED: BLUR (${preprocessed.sharpnessScore.toStringAsFixed(1)} < ${input.sharpnessThreshold})',
        ),
      );
    }

    if (preprocessed.isGlared) {
      totalWatch.stop();
      return PipelineFrameOutcome(
        extractionResult: null,
        nonBlockingHint: 'Tilt card slightly to reduce glare',
        debugMetrics: ScannerDebugMetrics(
          sharpnessScore: preprocessed.sharpnessScore,
          glareRatio: preprocessed.glareRatio,
          rejectedByGlareGate: true,
          prepMs: prepMs,
          ocrMs: 0,
          ocrPasses: 0,
          latencyMs: totalWatch.elapsedMilliseconds,
          statusNote:
              'REJECTED: GLARE (${(preprocessed.glareRatio * 100).toStringAsFixed(1)}% > ${(input.glareThreshold * 100).toStringAsFixed(0)}%)',
        ),
      );
    }

    if (input.mode == ScanMode.graded) {
      return _processGradedFrame(
        input: input,
        preprocessed: preprocessed,
        prepMs: prepMs,
        totalWatch: totalWatch,
      );
    }
    return _processRawFrame(
      input: input,
      preprocessed: preprocessed,
      prepMs: prepMs,
      totalWatch: totalWatch,
    );
  }

  Future<PipelineFrameOutcome> _processRawFrame({
    required RawFrameInput input,
    required PreprocessedFrameResult preprocessed,
    required int prepMs,
    required Stopwatch totalWatch,
  }) async {
    final topPayload = preprocessed.topStrip!;
    final bottomTriPass = preprocessed.bottomStripTriPass!;
    final ocrWatch = Stopwatch()..start();
    var ocrPasses = 2;

    // Pass 1: Run topStrip OCR and bottomStrip rawGray OCR concurrently (2 calls).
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

    // Gate fallback bottom passes: only run when a card is aligned (topStrip
    // yielded cardName or HP) and cap to at most 1 fallback pass per frame.
    final hasCardPresence =
        (topData.cardName != null && topData.cardName!.isNotEmpty) ||
            topData.hp != null;

    if (numberMatch == null && hasCardPresence) {
      final (passName, payload) = _selectFallbackPass(bottomTriPass);
      activePass = passName;
      ocrPasses += 1;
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
    }

    ocrWatch.stop();
    final ocrMs = ocrWatch.elapsedMilliseconds;

    final bottomMeta = CollectorNumberParser.parseBottomMetadata(bottomMetaText);
    final setCode = numberMatch?.setCodeHint ?? bottomMeta.setCode;

    totalWatch.stop();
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

    DebugFrameArtifacts? debugArtifacts;
    if (input.captureDebugSnapshot) {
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
      debugArtifacts = DebugFrameArtifacts(
        croppedCard: preprocessed.croppedCard,
        roiPngs: debugRoiPngs,
      );
    }

    return PipelineFrameOutcome(
      extractionResult: extraction,
      debugArtifacts: debugArtifacts,
      debugMetrics: ScannerDebugMetrics(
        sharpnessScore: preprocessed.sharpnessScore,
        glareRatio: preprocessed.glareRatio,
        activeBottomPass: activePass,
        parsedName: topData.cardName,
        parsedNumber: numberMatch?.formatted,
        roiOcrTexts: roiTexts,
        prepMs: prepMs,
        ocrMs: ocrMs,
        ocrPasses: ocrPasses,
        latencyMs: totalWatch.elapsedMilliseconds,
        statusNote:
            'Name=${topData.cardName ?? "?"} #=${numberMatch?.formatted ?? "?"} HP=${topData.hp ?? "?"}',
      ),
    );
  }

  Future<PipelineFrameOutcome> _processGradedFrame({
    required RawFrameInput input,
    required PreprocessedFrameResult preprocessed,
    required int prepMs,
    required Stopwatch totalWatch,
  }) async {
    final triPass = preprocessed.slabLabelTriPass!;
    final ocrWatch = Stopwatch()..start();
    var ocrPasses = 2;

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

    if (!_isGradedComplete(bestSlabData) &&
        (pass1Blocks.isNotEmpty || barcodes.isNotEmpty)) {
      final (passName, payload) = _selectFallbackPass(triPass);
      activePass = passName;
      ocrPasses += 1;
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
    }

    ocrWatch.stop();
    final ocrMs = ocrWatch.elapsedMilliseconds;
    totalWatch.stop();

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

    DebugFrameArtifacts? debugArtifacts;
    if (input.captureDebugSnapshot) {
      final debugRoiPngs = <String, Uint8List>{
        if (triPass.rawGray.encodedPngBytes != null)
          'slab_label_raw.png': triPass.rawGray.encodedPngBytes!,
        if (triPass.clahe.encodedPngBytes != null)
          'slab_label_clahe.png': triPass.clahe.encodedPngBytes!,
        if (triPass.inverted?.encodedPngBytes != null)
          'slab_label_inverted.png': triPass.inverted!.encodedPngBytes!,
      };
      debugArtifacts = DebugFrameArtifacts(
        croppedCard: preprocessed.croppedCard,
        roiPngs: debugRoiPngs,
      );
    }

    return PipelineFrameOutcome(
      extractionResult: extraction,
      debugArtifacts: debugArtifacts,
      debugMetrics: ScannerDebugMetrics(
        sharpnessScore: preprocessed.sharpnessScore,
        glareRatio: preprocessed.glareRatio,
        activeBottomPass: activePass,
        parsedName: bestSlabData.cardName,
        parsedNumber: bestSlabData.collectorNumber?.formatted,
        roiOcrTexts: roiTexts,
        detectedBarcodes: barcodes,
        prepMs: prepMs,
        ocrMs: ocrMs,
        ocrPasses: ocrPasses,
        latencyMs: totalWatch.elapsedMilliseconds,
        statusNote:
            'Grader=${bestSlabData.grader ?? "?"} Grade=${bestSlabData.grade ?? "?"} Cert=${bestSlabData.certNumber ?? "?"}',
      ),
    );
  }

  /// Picks at most one fallback enhancement pass per frame: inverted for dark
  /// borders (`meanLuminance < 90`), otherwise CLAHE.
  static (String, VisionImagePayload) _selectFallbackPass(
    TriPassPayload triPass,
  ) {
    if (triPass.meanLuminance < kDarkRoiMeanLuminanceThreshold &&
        triPass.inverted != null) {
      return ('inverted', triPass.inverted!);
    }
    return ('clahe', triPass.clahe);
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
