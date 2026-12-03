import '../../data/vision/frame_preprocessor.dart';
import '../entities/extracted_card_data.dart';
import '../entities/ocr_text_block.dart';
import '../entities/parsed_ocr_data.dart';
import '../entities/scan_mode.dart';
import '../entities/scanner_debug_metrics.dart';
import '../parsers/collector_number_parser.dart';
import '../parsers/slab_label_parser.dart';
import '../parsers/top_strip_parser.dart';
import '../services/on_device_vision_engine.dart';

class CaptureDebugSource {
  const CaptureDebugSource({
    required this.mode,
    required this.croppedCard,
    this.capturedAt,
    this.debugGeometry,
    this.previewAspectRatio,
    this.sensorOrientation = 90,
    this.topStrip,
    this.bottomLeftCorner,
    this.bottomRightCorner,
    this.roiTriPass,
  });

  final ScanMode mode;
  final CroppedCardSnapshot croppedCard;
  final DateTime? capturedAt;
  final PreprocessDebugGeometry? debugGeometry;
  final double? previewAspectRatio;
  final int sensorOrientation;
  final VisionImagePayload? topStrip;
  final CornerTriPassPayload? bottomLeftCorner;
  final CornerTriPassPayload? bottomRightCorner;
  final TriPassPayload? roiTriPass;
}

class CapturePipelineOutcome {
  const CapturePipelineOutcome({
    required this.extractedData,
    required this.debugMetrics,
    required this.debugSource,
  });

  final ExtractedCardData extractedData;
  final ScannerDebugMetrics debugMetrics;
  final CaptureDebugSource debugSource;
}

class CardScanPipeline {
  const CardScanPipeline({
    required this._preprocessor,
    required this._visionEngine,
    this._paddleVisionEngine,
  });

  static const String paddleSourceTag = 'paddle_onnx';

  static final RegExp _partialRuleBoxCuePattern = RegExp(
    r'\b(?:knocked|knecked|oppone\w*|oppan\w*|apponent|opponent|prize|prise|rule)\b',
    caseSensitive: false,
  );

  final FramePreprocessor _preprocessor;
  final OnDeviceVisionEngine _visionEngine;
  final OnDeviceVisionEngine? _paddleVisionEngine;

  Future<PreprocessedPhotoResult> preprocessPhoto(CapturedPhotoInput input) =>
      _preprocessor.preprocessCapturedPhoto(input);

  Future<CapturePipelineOutcome> processCapturedPhoto(
    CapturedPhotoInput input,
  ) async {
    final prepWatch = Stopwatch()..start();
    final preprocessed = await preprocessPhoto(input);
    prepWatch.stop();

    return processPreprocessedPhoto(
      preprocessed: preprocessed,
      input: input,
      prepMs: prepWatch.elapsedMilliseconds,
    );
  }

  Future<CapturePipelineOutcome> processPreprocessedPhoto({
    required PreprocessedPhotoResult preprocessed,
    required CapturedPhotoInput input,
    required int prepMs,
    int blurRetryCount = 0,
    int captureMs = 0,
  }) async {
    final ocrPhaseWatch = Stopwatch()..start();

    if (input.mode == ScanMode.graded) {
      return _processGradedCapture(
        preprocessed: preprocessed,
        input: input,
        prepMs: prepMs,
        ocrPhaseWatch: ocrPhaseWatch,
        blurRetryCount: blurRetryCount,
        captureMs: captureMs,
        forcePaddleForBottom: input.forcePaddleForBottom,
      );
    }
    return _processRawCapture(
      preprocessed: preprocessed,
      input: input,
      prepMs: prepMs,
      ocrPhaseWatch: ocrPhaseWatch,
      blurRetryCount: blurRetryCount,
      captureMs: captureMs,
      forcePaddleForBottom: input.forcePaddleForBottom,
    );
  }

  Future<CapturePipelineOutcome> _processRawCapture({
    required PreprocessedPhotoResult preprocessed,
    required CapturedPhotoInput input,
    required int prepMs,
    required Stopwatch ocrPhaseWatch,
    required int blurRetryCount,
    required int captureMs,
    required bool forcePaddleForBottom,
  }) async {
    final topPayload = preprocessed.topStrip!;
    final topTriPass = preprocessed.topStripTriPass;
    final blCorner = preprocessed.bottomLeftCorner!;
    final brCorner = preprocessed.bottomRightCorner!;
    final wideTriPass = preprocessed.bottomStripTriPass;

    final ocrWatch = Stopwatch()..start();
    var ocrPasses = 2;
    final passSequence = <String>[
      'topStrip',
      'bottomLeft(${blCorner.pass1Label})',
    ];

    // Step 1: Run topStrip + bottomLeft Pass 1 concurrently.
    final initialResults = await Future.wait([
      _visionEngine.recognizeText(topPayload),
      _visionEngine.recognizeText(blCorner.pass1),
    ]);

    final topBlocks = initialResults[0];
    final blPass1Blocks = initialResults[1];
    final topData = TopStripParser.parse(topBlocks);

    final roiTexts = <String, String>{
      'topStrip': topBlocks.map((b) => b.text).join(' | '),
    };
    final rawLines = <String>[
      ...topBlocks.map((b) => b.text),
    ];

    CollectorNumberMatch? numberMatch;
    String? numberSource;
    String? collectorNumberPass;
    String? setCode;
    String? setCodeSource;
    String? regMark;
    String? regMarkSource;
    final parserRepairs = <String>[];
    void recordRepairs(List<String> repairs) {
      for (final repair in repairs) {
        if (!parserRepairs.contains(repair)) {
          parserRepairs.add(repair);
        }
      }
    }
    recordRepairs(topData.repairs);

    var resolvedCardName = topData.cardName;
    var resolvedCardNameSource = resolvedCardName != null
        ? (topData.repairs.contains('inferred_tag_team_gx')
            ? 'rule_inferred'
            : 'ocr_raw')
        : null;
    var resolvedHp = topData.hp;
    var resolvedHpSource = resolvedHp != null ? 'ocr_raw' : null;

    void absorbTopCandidate(
      TopStripData candidate, {
      required String sourceTag,
    }) {
      recordRepairs(candidate.repairs);
      if (candidate.cardName != null) {
        final shouldAdoptName = resolvedCardName == null ||
            (!TopStripParser.hasCardTypeSuffix(resolvedCardName!) &&
                TopStripParser.hasCardTypeSuffix(candidate.cardName!));
        if (shouldAdoptName) {
          resolvedCardName = candidate.cardName;
          resolvedCardNameSource = candidate.repairs.contains('inferred_tag_team_gx')
              ? 'rule_inferred'
              : sourceTag;
        }
      }
      if (resolvedHp == null && candidate.hp != null) {
        resolvedHp = candidate.hp;
        resolvedHpSource = sourceTag;
      }
    }

    // Step 1b: Multi-pass topStrip fallback only when cardName is missing.
    if (resolvedCardName == null && topTriPass != null) {
      final topFallbackQueue = <(String roiKey, String sourceTag, VisionImagePayload img)>[
        if (topTriPass.meanLuminance < kDarkRoiMeanLuminanceThreshold) ...[
          ('topStrip(inverted)', 'ocr_inverted', topTriPass.inverted),
          ('topStrip(clahe)', 'ocr_clahe', topTriPass.clahe),
        ] else ...[
          ('topStrip(clahe)', 'ocr_clahe', topTriPass.clahe),
          ('topStrip(inverted)', 'ocr_inverted', topTriPass.inverted),
        ],
      ];

      for (final (roiKey, sourceTag, img) in topFallbackQueue) {
        ocrPasses += 1;
        passSequence.add(roiKey);
        final blocks = await _visionEngine.recognizeText(img);
        roiTexts[roiKey] = blocks.map((b) => b.text).join(' | ');
        for (final b in blocks) {
          rawLines.add(b.text);
        }
        absorbTopCandidate(
          TopStripParser.parse(blocks),
          sourceTag: sourceTag,
        );
        if (resolvedCardName != null && resolvedHp != null) {
          break;
        }
      }
    }

    var activePass = blCorner.pass1Label;

    void absorbBottomPass({
      required String roiKey,
      required String passLabel,
      required List<OcrTextBlock> blocks,
    }) {
      final joined = blocks.map((b) => b.text).join(' ').trim();
      roiTexts[roiKey] = joined;
      for (final b in blocks) {
        rawLines.add(b.text);
      }

      final sourceTag = 'ocr_$passLabel';
      final candidateNumber = CollectorNumberParser.parse(joined);
      final meta = CollectorNumberParser.parseBottomMetadata(joined);

      if (numberMatch == null && candidateNumber != null) {
        numberMatch = candidateNumber;
        numberSource = sourceTag;
        collectorNumberPass = roiKey;
        recordRepairs(candidateNumber.repairs);
        if (candidateNumber.setCodeHint != null) {
          setCode = candidateNumber.setCodeHint;
          setCodeSource = sourceTag;
        }
        if (candidateNumber.regulationMarkHint != null) {
          regMark = candidateNumber.regulationMarkHint;
          regMarkSource = sourceTag;
        }
      }
      if (setCode == null && meta.setCode != null) {
        setCode = meta.setCode;
        setCodeSource = sourceTag;
        recordRepairs(meta.repairs);
      }
      if (regMark == null && meta.regulationMark != null) {
        regMark = meta.regulationMark;
        regMarkSource = meta.repairs.contains('inferred_reg_mark_g')
            ? 'inferred_reg_mark_g'
            : sourceTag;
        recordRepairs(meta.repairs);
      }
    }

    absorbBottomPass(
      roiKey: 'bottomLeft(${blCorner.pass1Label})',
      passLabel: blCorner.pass1Label,
      blocks: blPass1Blocks,
    );

    if (numberMatch == null) {
      final cornerQueue = <(String roiKey, String label, VisionImagePayload img)>[
        ('bottomLeft(${blCorner.pass2Label})', blCorner.pass2Label, blCorner.pass2),
        ('bottomRight(${brCorner.pass1Label})', brCorner.pass1Label, brCorner.pass1),
        ('bottomLeft(${blCorner.pass3Label})', blCorner.pass3Label, blCorner.pass3),
        ('bottomRight(${brCorner.pass2Label})', brCorner.pass2Label, brCorner.pass2),
        ('bottomRight(${brCorner.pass3Label})', brCorner.pass3Label, brCorner.pass3),
      ];

      for (final (roiKey, label, img) in cornerQueue) {
        activePass = roiKey;
        ocrPasses += 1;
        passSequence.add(roiKey);
        final blocks = await _visionEngine.recognizeText(img);
        absorbBottomPass(roiKey: roiKey, passLabel: label, blocks: blocks);
        if (numberMatch != null) {
          break;
        }
      }
    }

    // Last-resort wide bottomStrip fallback only if both corners missed.
    if (numberMatch == null && wideTriPass != null) {
      final fallbackWide = <(String roiKey, String label, VisionImagePayload img)>[
        ('bottomStrip(raw)', 'raw', wideTriPass.rawGray),
        if (wideTriPass.meanLuminance < kDarkRoiMeanLuminanceThreshold) ...[
          ('bottomStrip(inverted)', 'inverted', wideTriPass.inverted),
          ('bottomStrip(clahe)', 'clahe', wideTriPass.clahe),
        ] else ...[
          ('bottomStrip(clahe)', 'clahe', wideTriPass.clahe),
          ('bottomStrip(inverted)', 'inverted', wideTriPass.inverted),
        ],
      ];

      for (final (roiKey, label, img) in fallbackWide) {
        activePass = roiKey;
        ocrPasses += 1;
        passSequence.add(roiKey);
        final blocks = await _visionEngine.recognizeText(img);
        absorbBottomPass(roiKey: roiKey, passLabel: label, blocks: blocks);
        if (numberMatch != null) {
          break;
        }
      }
    }

    // Dark-corner regulation mark backfill: inverted pass1 often turns dark
    // white-on-black pills ([F]) into black-outlined graphics, while clahe_raw
    // reads the letter cleanly.
    if (numberMatch != null &&
        regMark == null &&
        blCorner.isDark &&
        !passSequence.contains('bottomLeft(${blCorner.pass3Label})')) {
      final passKey = 'bottomLeft(${blCorner.pass3Label})';
      ocrPasses += 1;
      passSequence.add(passKey);
      final blocks = await _visionEngine.recognizeText(blCorner.pass3);
      absorbBottomPass(
        roiKey: passKey,
        passLabel: blCorner.pass3Label,
        blocks: blocks,
      );
    }

    // Rule-box suffix rescue: if topStrip dropped a foil suffix (e.g. V/ex)
    // and bottomLeft stopped early with only a partial rule-box snippet
    // ("your oppone", "is Knocked"), run wide bottomStrip(raw) so rule text is intact.
    if (resolvedCardName != null &&
        resolvedHp != null &&
        !TopStripParser.hasCardTypeSuffix(resolvedCardName!) &&
        wideTriPass != null &&
        !passSequence.contains('bottomStrip(raw)')) {
      final currentBottomTexts = roiTexts.entries
          .where((e) => !e.key.startsWith('topStrip'))
          .map((e) => e.value)
          .toList(growable: false);
      final alreadyInferred = TopStripParser.inferSuffixFromBottomTexts(
        resolvedCardName!,
        currentBottomTexts,
      );
      if (alreadyInferred == null &&
          currentBottomTexts.any(_partialRuleBoxCuePattern.hasMatch)) {
        final suffixPasses = <(String roiKey, String label, VisionImagePayload img)>[
          ('bottomStrip(raw)', 'raw', wideTriPass.rawGray),
          ('bottomStrip(clahe)', 'clahe', wideTriPass.clahe),
        ];
        for (final (roiKey, label, img) in suffixPasses) {
          if (passSequence.contains(roiKey)) {
            continue;
          }
          ocrPasses += 1;
          passSequence.add(roiKey);
          final blocks = await _visionEngine.recognizeText(img);
          absorbBottomPass(roiKey: roiKey, passLabel: label, blocks: blocks);
          final rescued = TopStripParser.inferSuffixFromBottomTexts(
            resolvedCardName!,
            [roiTexts[roiKey] ?? ''],
          );
          if (rescued != null) {
            break;
          }
        }
      }
    }

    ocrWatch.stop();
    final ocrMs = ocrWatch.elapsedMilliseconds;

    var paddleOcrMs = 0;
    final paddleEngine = _paddleVisionEngine;
    if (paddleEngine != null &&
        (numberMatch == null || forcePaddleForBottom || resolvedCardName == null)) {
      final paddleWatch = Stopwatch()..start();
      var paddleFoundNumber = numberMatch != null && !forcePaddleForBottom;

      if (resolvedCardName == null) {
        ocrPasses += 1;
        const paddleTopKey = 'paddle_topStrip(raw)';
        passSequence.add(paddleTopKey);
        final topPaddleBlocks = await paddleEngine.recognizeText(topPayload);
        roiTexts[paddleTopKey] =
            topPaddleBlocks.map((b) => b.text).join(' | ');
        for (final b in topPaddleBlocks) {
          rawLines.add(b.text);
        }
        absorbTopCandidate(
          TopStripParser.parse(topPaddleBlocks),
          sourceTag: paddleSourceTag,
        );
      }

      Future<void> runPaddlePasses(
        List<(String roiKey, VisionImagePayload payload)> passes,
      ) async {
        for (final (paddlePassKey, payload) in passes) {
          ocrPasses += 1;
          passSequence.add(paddlePassKey);
          final blocks = await paddleEngine.recognizeText(payload);
          final joined = blocks.map((b) => b.text).join(' ').trim();
          roiTexts[paddlePassKey] =
              blocks.map((b) => b.text).join(' | ');
          for (final b in blocks) {
            rawLines.add(b.text);
          }

          final candidateNumber = CollectorNumberParser.parse(joined);
          final meta = CollectorNumberParser.parseBottomMetadata(joined);

          if (candidateNumber != null) {
            paddleFoundNumber = true;
            if (numberMatch == null || forcePaddleForBottom) {
              numberMatch = candidateNumber;
              numberSource = paddleSourceTag;
              activePass = paddlePassKey;
              collectorNumberPass = paddlePassKey;
              recordRepairs(candidateNumber.repairs);
            }
            if (candidateNumber.setCodeHint != null &&
                (setCode == null || forcePaddleForBottom)) {
              setCode = candidateNumber.setCodeHint;
              setCodeSource = paddleSourceTag;
            }
            if (candidateNumber.regulationMarkHint != null &&
                (regMark == null || forcePaddleForBottom)) {
              regMark = candidateNumber.regulationMarkHint;
              regMarkSource = paddleSourceTag;
            }
          }
          if (meta.setCode != null &&
              (setCode == null ||
                  (forcePaddleForBottom && candidateNumber != null))) {
            setCode = meta.setCode;
            setCodeSource = paddleSourceTag;
            recordRepairs(meta.repairs);
          }
          if (meta.regulationMark != null &&
              (regMark == null ||
                  (forcePaddleForBottom && candidateNumber != null))) {
            regMark = meta.regulationMark;
            regMarkSource = meta.repairs.contains('inferred_reg_mark_g')
                ? 'inferred_reg_mark_g'
                : paddleSourceTag;
            recordRepairs(meta.repairs);
          }
          if (paddleFoundNumber) {
            break;
          }
        }
      }

      List<(String, VisionImagePayload)> primaryCornerPasses(
        String cornerName,
        CornerTriPassPayload corner,
      ) {
        final rawPayload = corner.raw ??
            (corner.pass1Label == 'raw' ? corner.pass1 : corner.pass3);
        return [
          ('paddle_$cornerName(raw)', rawPayload),
          if (corner.meanLuminance < kDarkCornerLuminanceThreshold)
            (
              'paddle_$cornerName(${corner.pass2Label})',
              corner.pass2Label == 'hollow_erode' ? corner.pass2 : corner.pass1,
            ),
        ];
      }

      if (numberMatch == null || forcePaddleForBottom) {
        await runPaddlePasses(primaryCornerPasses('bottomLeft', blCorner));
        if (!paddleFoundNumber) {
          await runPaddlePasses(primaryCornerPasses('bottomRight', brCorner));
        }
        if (!paddleFoundNumber) {
          final secondaryPasses = <(String, VisionImagePayload)>[
            (
              'paddle_bottomLeft(${blCorner.isDark ? blCorner.pass3Label : blCorner.pass2Label})',
              blCorner.isDark ? blCorner.pass3 : blCorner.pass2,
            ),
            (
              'paddle_bottomRight(${brCorner.isDark ? brCorner.pass3Label : brCorner.pass2Label})',
              brCorner.isDark ? brCorner.pass3 : brCorner.pass2,
            ),
            if (wideTriPass != null) ('paddle_bottomStrip(raw)', wideTriPass.rawGray),
          ];
          await runPaddlePasses(secondaryPasses);
        }
      }

      paddleWatch.stop();
      paddleOcrMs = paddleWatch.elapsedMilliseconds;
    }

    if (resolvedCardName != null && resolvedHp != null) {
      final bottomTexts = roiTexts.entries
          .where((e) => !e.key.startsWith('topStrip') && e.key != 'paddle_topStrip(raw)')
          .map((e) => e.value);
      final inferred = TopStripParser.inferSuffixFromBottomTexts(
        resolvedCardName!,
        bottomTexts,
      );
      if (inferred != null) {
        resolvedCardName = inferred.name;
        resolvedCardNameSource = 'rule_inferred';
        recordRepairs([inferred.repair]);
      }
    }

    ocrPhaseWatch.stop();
    final totalMs = prepMs + ocrPhaseWatch.elapsedMilliseconds;

    final extracted = ExtractedFieldsPayload(
      cardName: ExtractedField<String>(
        value: resolvedCardName,
        source: resolvedCardNameSource,
      ),
      collectorNumber: ExtractedField<String>(
        value: numberMatch?.formatted,
        source: numberSource,
      ),
      setCode: ExtractedField<String>(
        value: setCode,
        source: setCodeSource,
      ),
      regulationMark: ExtractedField<String>(
        value: regMark,
        source: regMarkSource,
      ),
      hp: ExtractedField<int>(
        value: resolvedHp,
        source: resolvedHpSource,
      ),
    );

    final captureMetrics = CaptureMetrics(
      sharpnessScore: preprocessed.sharpnessScore,
      glareRatio: preprocessed.glareRatio,
      isBlurry: preprocessed.isBlurry,
      hasGlare: preprocessed.hasGlare,
      cardAutoCropped: preprocessed.cardAutoCropped,
      prepMs: prepMs,
      ocrMs: ocrMs,
      paddleOcrMs: paddleOcrMs,
      totalMs: totalMs,
      ocrPassesUsed: ocrPasses,
      captureMs: captureMs,
      blurRetryCount: blurRetryCount,
      localGlareRatio: preprocessed.localGlareRatio,
      glareZone: preprocessed.glareZone,
    );

    final readyForValidation = extracted.cardName.hasValue &&
        extracted.collectorNumber.hasValue &&
        !preprocessed.isBlurry &&
        !preprocessed.hasGlare;

    final data = ExtractedCardData(
      mode: ScanMode.raw,
      readyForValidation: readyForValidation,
      captureMetrics: captureMetrics,
      extracted: extracted,
      rawLines: rawLines,
      croppedCardJpegPath: preprocessed.croppedCardJpegPath,
    );

    final qualityFlag = preprocessed.isBlurry
        ? 'BLUR_WARN'
        : preprocessed.hasGlare
            ? 'GLARE_WARN'
            : 'OK';

    return CapturePipelineOutcome(
      extractedData: data,
      debugSource: CaptureDebugSource(
        mode: ScanMode.raw,
        croppedCard: preprocessed.croppedCard,
        capturedAt: DateTime.now(),
        debugGeometry: preprocessed.debugGeometry,
        previewAspectRatio: input.previewAspectRatio,
        sensorOrientation: input.sensorOrientation,
        topStrip: topPayload,
        bottomLeftCorner: blCorner,
        bottomRightCorner: brCorner,
        roiTriPass: wideTriPass,
      ),
      debugMetrics: ScannerDebugMetrics(
        sharpnessScore: preprocessed.sharpnessScore,
        glareRatio: preprocessed.glareRatio,
        localGlareRatio: preprocessed.localGlareRatio,
        glareZone: preprocessed.glareZone,
        zoneGlareRatios: preprocessed.zoneGlareRatios,
        isBlurry: preprocessed.isBlurry,
        hasGlare: preprocessed.hasGlare,
        cardAutoCropped: preprocessed.cardAutoCropped,
        autoCropStrategy: preprocessed.autoCropStrategy,
        autoCropFallbackReason: preprocessed.autoCropFallbackReason,
        autoCropAreaFraction: preprocessed.autoCropAreaFraction,
        autoCropAspectRatio: preprocessed.autoCropAspectRatio,
        warpMinEdgeRatio: preprocessed.warpMinEdgeRatio,
        warpMinCornerAngleDeg: preprocessed.warpMinCornerAngleDeg,
        warpMaxCornerAngleDeg: preprocessed.warpMaxCornerAngleDeg,
        topCandidateContours: List<String>.unmodifiable(
          preprocessed.topCandidateContours.map((c) => c.toLogString()),
        ),
        topStripSharpness: preprocessed.topStripSharpness,
        bottomStripSharpness: preprocessed.bottomStripSharpness,
        blMeanLuma: preprocessed.blMeanLuma,
        brMeanLuma: preprocessed.brMeanLuma,
        roiMeanLuma: preprocessed.roiMeanLuma,
        blIsDark: preprocessed.blIsDark,
        brIsDark: preprocessed.brIsDark,
        roiIsDark: preprocessed.roiIsDark,
        ocrPassSequence: List<String>.unmodifiable(passSequence),
        collectorNumberPass: collectorNumberPass,
        activeBottomPass: activePass,
        parserRepairs: List<String>.unmodifiable(parserRepairs),
        parsedName: resolvedCardName,
        parsedNameSource: extracted.cardName.source,
        parsedNumber: numberMatch?.formatted,
        parsedSetCode: setCode,
        parsedRegulationMark: regMark,
        parsedHp: topData.hp,
        roiOcrTexts: roiTexts,
        prepMs: prepMs,
        prepDecodeMs: preprocessed.prepDecodeMs,
        prepCropMs: preprocessed.prepCropMs,
        prepRoiMs: preprocessed.prepRoiMs,
        ocrMs: ocrMs,
        paddleOcrMs: paddleOcrMs,
        ocrPasses: ocrPasses,
        totalMs: totalMs,
        captureMs: captureMs,
        blurRetryCount: blurRetryCount,
        statusNote:
            '[$qualityFlag] Name=${resolvedCardName ?? "?"} #=${numberMatch?.formatted ?? "?"} HP=${topData.hp ?? "?"}',
      ),
    );
  }

  Future<CapturePipelineOutcome> _processGradedCapture({
    required PreprocessedPhotoResult preprocessed,
    required CapturedPhotoInput input,
    required int prepMs,
    required Stopwatch ocrPhaseWatch,
    required int blurRetryCount,
    required int captureMs,
    required bool forcePaddleForBottom,
  }) async {
    final triPass = preprocessed.slabLabelTriPass!;
    final ocrWatch = Stopwatch()..start();
    var ocrPasses = 2;
    final passSequence = <String>[
      'slabBarcode',
      'slabLabel(raw)',
    ];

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
    var bestSource = 'ocr_raw';
    var activePass = 'raw';
    var collectorNumberPass =
        bestSlabData.collectorNumber != null ? 'slabLabel(raw)' : null;

    if (!_isGradedComplete(bestSlabData)) {
      final remainingPasses =
          <(String name, String source, VisionImagePayload payload)>[
        ('clahe', 'ocr_clahe', triPass.clahe),
        if (triPass.meanLuminance < kDarkRoiMeanLuminanceThreshold)
          ('inverted', 'ocr_inverted', triPass.inverted),
      ];

      for (final (passName, sourceTag, payload) in remainingPasses) {
        activePass = passName;
        ocrPasses += 1;
        final passKey = 'slabLabel($passName)';
        passSequence.add(passKey);
        final blocks = await _visionEngine.recognizeText(payload);
        roiTexts[passKey] = blocks.map((b) => b.text).join(' | ');
        for (final b in blocks) {
          rawLines.add(b.text);
        }

        final parsed = SlabLabelParser.parseBlocks(
          blocks,
          barcodeValue: primaryBarcode,
        );
        if (_slabCompleteness(parsed) > _slabCompleteness(bestSlabData)) {
          bestSlabData = parsed;
          bestSource = sourceTag;
          if (parsed.collectorNumber != null) {
            collectorNumberPass = passKey;
          }
        }
        if (_isGradedComplete(bestSlabData)) {
          break;
        }
      }
    }

    ocrWatch.stop();
    final ocrMs = ocrWatch.elapsedMilliseconds;

    var grader = bestSlabData.grader;
    var grade = bestSlabData.grade;
    var cardName = bestSlabData.cardName;
    var collectorNumber = bestSlabData.collectorNumber;
    var releaseYear = bestSlabData.releaseYear;
    var setLine = bestSlabData.setLine;
    var certNumber = bestSlabData.certNumber;
    final certFromBarcode = bestSlabData.certFromBarcode;

    var graderSource = grader != null ? bestSource : null;
    var gradeSource = grade != null ? bestSource : null;
    var cardNameSource = cardName != null ? bestSource : null;
    var collectorNumberSource = collectorNumber != null ? bestSource : null;
    var setCode = bestSlabData.setCode ?? collectorNumber?.setCodeHint;
    var setCodeSource = setCode != null ? bestSource : null;
    var certSource = certFromBarcode
        ? 'barcode'
        : (certNumber != null ? bestSource : null);

    var paddleOcrMs = 0;
    final paddleEngine = _paddleVisionEngine;
    final missingGradedFields = grader == null || grade == null || cardName == null;
    if (paddleEngine != null && (missingGradedFields || forcePaddleForBottom)) {
      final paddleWatch = Stopwatch()..start();
      ocrPasses += 1;
      passSequence.add('slabLabel(paddle_raw)');
      final paddleRawBlocks = await paddleEngine.recognizeText(triPass.rawGray);
      roiTexts['slabLabel(paddle_raw)'] =
          paddleRawBlocks.map((b) => b.text).join(' | ');
      for (final b in paddleRawBlocks) {
        rawLines.add(b.text);
      }

      var paddleData = SlabLabelParser.parseBlocks(
        paddleRawBlocks,
        barcodeValue: primaryBarcode,
      );
      var paddlePass = 'paddle_raw';
      var paddlePassKey = 'slabLabel(paddle_raw)';

      final paddleMissing = paddleData.grader == null ||
          paddleData.grade == null ||
          paddleData.cardName == null;
      if (paddleMissing &&
          triPass.meanLuminance < kDarkRoiMeanLuminanceThreshold) {
        ocrPasses += 1;
        passSequence.add('slabLabel(paddle_inv)');
        final paddleInvBlocks =
            await paddleEngine.recognizeText(triPass.inverted);
        roiTexts['slabLabel(paddle_inv)'] =
            paddleInvBlocks.map((b) => b.text).join(' | ');
        for (final b in paddleInvBlocks) {
          rawLines.add(b.text);
        }
        final invData = SlabLabelParser.parseBlocks(
          paddleInvBlocks,
          barcodeValue: primaryBarcode,
        );
        if (_slabCompleteness(invData) > _slabCompleteness(paddleData)) {
          paddleData = invData;
          paddlePass = 'paddle_inverted';
          paddlePassKey = 'slabLabel(paddle_inv)';
        }
      }

      paddleWatch.stop();
      paddleOcrMs = paddleWatch.elapsedMilliseconds;
      activePass = paddlePass;

      bool shouldAdopt(Object? paddleVal, Object? mlkitVal) =>
          paddleVal != null && (mlkitVal == null || forcePaddleForBottom);

      if (shouldAdopt(paddleData.grader, grader)) {
        grader = paddleData.grader;
        graderSource = paddleSourceTag;
      }
      if (shouldAdopt(paddleData.grade, grade)) {
        grade = paddleData.grade;
        gradeSource = paddleSourceTag;
      }
      if (shouldAdopt(paddleData.cardName, cardName)) {
        cardName = paddleData.cardName;
        cardNameSource = paddleSourceTag;
      }
      if (shouldAdopt(paddleData.collectorNumber, collectorNumber)) {
        collectorNumber = paddleData.collectorNumber;
        collectorNumberSource = paddleSourceTag;
        collectorNumberPass = paddlePassKey;
      }
      final paddleSetCode =
          paddleData.setCode ?? paddleData.collectorNumber?.setCodeHint;
      if (shouldAdopt(paddleSetCode, setCode)) {
        setCode = paddleSetCode;
        setCodeSource = paddleSourceTag;
      }
      if (shouldAdopt(paddleData.releaseYear, releaseYear)) {
        releaseYear = paddleData.releaseYear;
      }
      if (shouldAdopt(paddleData.setLine, setLine)) {
        setLine = paddleData.setLine;
      }
      // Preserve ML Kit barcode certNumber priority unconditionally.
      if (!certFromBarcode && shouldAdopt(paddleData.certNumber, certNumber)) {
        certNumber = paddleData.certNumber;
        certSource = paddleSourceTag;
      }
    }

    ocrPhaseWatch.stop();
    final totalMs = prepMs + ocrPhaseWatch.elapsedMilliseconds;

    final extracted = ExtractedFieldsPayload(
      cardName: ExtractedField<String>(
        value: cardName,
        source: cardNameSource,
      ),
      collectorNumber: ExtractedField<String>(
        value: collectorNumber?.formatted,
        source: collectorNumberSource,
      ),
      setCode: ExtractedField<String>(
        value: setCode,
        source: setCodeSource,
      ),
    );

    final gradedData = GradedExtractionData(
      grader: ExtractedField<String>(
        value: grader,
        source: graderSource,
      ),
      grade: ExtractedField<String>(
        value: grade,
        source: gradeSource,
      ),
      certNumber: ExtractedField<String>(
        value: certNumber,
        source: certSource,
      ),
      certFromBarcode: certFromBarcode,
      releaseYear: releaseYear,
      setLine: setLine,
    );

    final readyForValidation = gradedData.grader.hasValue &&
        gradedData.grade.hasValue &&
        gradedData.certNumber.hasValue &&
        !preprocessed.isBlurry &&
        !preprocessed.hasGlare;

    final captureMetrics = CaptureMetrics(
      sharpnessScore: preprocessed.sharpnessScore,
      glareRatio: preprocessed.glareRatio,
      isBlurry: preprocessed.isBlurry,
      hasGlare: preprocessed.hasGlare,
      cardAutoCropped: preprocessed.cardAutoCropped,
      prepMs: prepMs,
      ocrMs: ocrMs,
      paddleOcrMs: paddleOcrMs,
      totalMs: totalMs,
      ocrPassesUsed: ocrPasses,
      captureMs: captureMs,
      blurRetryCount: blurRetryCount,
      localGlareRatio: preprocessed.localGlareRatio,
      glareZone: preprocessed.glareZone,
    );

    final data = ExtractedCardData(
      mode: ScanMode.graded,
      readyForValidation: readyForValidation,
      captureMetrics: captureMetrics,
      extracted: extracted,
      graded: gradedData,
      rawLines: rawLines,
      croppedCardJpegPath: preprocessed.croppedCardJpegPath,
    );

    return CapturePipelineOutcome(
      extractedData: data,
      debugSource: CaptureDebugSource(
        mode: ScanMode.graded,
        croppedCard: preprocessed.croppedCard,
        capturedAt: DateTime.now(),
        debugGeometry: preprocessed.debugGeometry,
        previewAspectRatio: input.previewAspectRatio,
        sensorOrientation: input.sensorOrientation,
        roiTriPass: triPass,
      ),
      debugMetrics: ScannerDebugMetrics(
        sharpnessScore: preprocessed.sharpnessScore,
        glareRatio: preprocessed.glareRatio,
        localGlareRatio: preprocessed.localGlareRatio,
        glareZone: preprocessed.glareZone,
        zoneGlareRatios: preprocessed.zoneGlareRatios,
        isBlurry: preprocessed.isBlurry,
        hasGlare: preprocessed.hasGlare,
        cardAutoCropped: preprocessed.cardAutoCropped,
        autoCropStrategy: preprocessed.autoCropStrategy,
        autoCropFallbackReason: preprocessed.autoCropFallbackReason,
        autoCropAreaFraction: preprocessed.autoCropAreaFraction,
        autoCropAspectRatio: preprocessed.autoCropAspectRatio,
        warpMinEdgeRatio: preprocessed.warpMinEdgeRatio,
        warpMinCornerAngleDeg: preprocessed.warpMinCornerAngleDeg,
        warpMaxCornerAngleDeg: preprocessed.warpMaxCornerAngleDeg,
        topCandidateContours: List<String>.unmodifiable(
          preprocessed.topCandidateContours.map((c) => c.toLogString()),
        ),
        topStripSharpness: preprocessed.topStripSharpness,
        bottomStripSharpness: preprocessed.bottomStripSharpness,
        roiMeanLuma: preprocessed.roiMeanLuma,
        roiIsDark: preprocessed.roiIsDark,
        ocrPassSequence: List<String>.unmodifiable(passSequence),
        collectorNumberPass: collectorNumberPass,
        activeBottomPass: activePass,
        parserRepairs: collectorNumber?.repairs ?? const [],
        parsedName: cardName,
        parsedNameSource: cardNameSource,
        parsedNumber: collectorNumber?.formatted,
        parsedSetCode: setCode,
        roiOcrTexts: roiTexts,
        detectedBarcodes: barcodes,
        prepMs: prepMs,
        prepDecodeMs: preprocessed.prepDecodeMs,
        prepCropMs: preprocessed.prepCropMs,
        prepRoiMs: preprocessed.prepRoiMs,
        ocrMs: ocrMs,
        paddleOcrMs: paddleOcrMs,
        ocrPasses: ocrPasses,
        totalMs: totalMs,
        captureMs: captureMs,
        blurRetryCount: blurRetryCount,
        statusNote:
            'Grader=${grader ?? "?"} Grade=${grade ?? "?"} Cert=${certNumber ?? "?"}',
      ),
    );
  }

  static bool _isGradedComplete(SlabLabelData data) =>
      data.grader != null &&
      data.grade != null &&
      data.certNumber != null &&
      data.cardName != null;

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
