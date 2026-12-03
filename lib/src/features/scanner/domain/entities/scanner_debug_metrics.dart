class ScannerDebugMetrics {
  const ScannerDebugMetrics({
    this.sharpnessScore = 0.0,
    this.glareRatio = 0.0,
    this.localGlareRatio = 0.0,
    this.glareZone,
    this.zoneGlareRatios = const {},
    this.isBlurry = false,
    this.hasGlare = false,
    this.cardAutoCropped = false,
    this.autoCropStrategy,
    this.autoCropFallbackReason,
    this.autoCropAreaFraction,
    this.autoCropAspectRatio,
    this.warpMinEdgeRatio,
    this.warpMinCornerAngleDeg,
    this.warpMaxCornerAngleDeg,
    this.topCandidateContours = const [],
    this.topStripSharpness,
    this.bottomStripSharpness,
    this.blMeanLuma,
    this.brMeanLuma,
    this.roiMeanLuma,
    this.blIsDark,
    this.brIsDark,
    this.roiIsDark,
    this.ocrPassSequence = const [],
    this.collectorNumberPass,
    this.activeBottomPass,
    this.parserRepairs = const [],
    this.parsedName,
    this.parsedNameSource,
    this.parsedNumber,
    this.parsedSetCode,
    this.parsedRegulationMark,
    this.parsedHp,
    this.roiOcrTexts = const {},
    this.detectedBarcodes = const [],
    this.prepMs = 0,
    this.prepDecodeMs,
    this.prepCropMs,
    this.prepRoiMs,
    this.ocrMs = 0,
    this.paddleOcrMs = 0,
    this.ocrPasses = 0,
    this.totalMs = 0,
    this.captureMs = 0,
    this.blurRetryCount = 0,
    this.focusMs = 0,
    this.afLockApplied,
    this.aeLockApplied,
    this.statusNote = 'Ready',
  });

  final double sharpnessScore;
  final double glareRatio;
  final double localGlareRatio;
  final String? glareZone;
  final Map<String, double> zoneGlareRatios;
  final bool isBlurry;
  final bool hasGlare;
  final bool cardAutoCropped;
  final String? autoCropStrategy;
  final String? autoCropFallbackReason;
  final double? autoCropAreaFraction;
  final double? autoCropAspectRatio;
  final double? warpMinEdgeRatio;
  final double? warpMinCornerAngleDeg;
  final double? warpMaxCornerAngleDeg;
  final List<String> topCandidateContours;
  final double? topStripSharpness;
  final double? bottomStripSharpness;
  final double? blMeanLuma;
  final double? brMeanLuma;
  final double? roiMeanLuma;
  final bool? blIsDark;
  final bool? brIsDark;
  final bool? roiIsDark;
  final List<String> ocrPassSequence;
  final String? collectorNumberPass;
  final String? activeBottomPass;
  final List<String> parserRepairs;
  final String? parsedName;
  final String? parsedNameSource;
  final String? parsedNumber;
  final String? parsedSetCode;
  final String? parsedRegulationMark;
  final int? parsedHp;
  final Map<String, String> roiOcrTexts;
  final List<String> detectedBarcodes;
  final int prepMs;
  final int? prepDecodeMs;
  final int? prepCropMs;
  final int? prepRoiMs;
  final int ocrMs;
  final int paddleOcrMs;
  final int ocrPasses;
  final int totalMs;
  final int captureMs;
  final int blurRetryCount;
  final int focusMs;
  final bool? afLockApplied;
  final bool? aeLockApplied;
  final String statusNote;

  ScannerDebugMetrics copyWith({
    double? localGlareRatio,
    String? glareZone,
    Map<String, double>? zoneGlareRatios,
    int? captureMs,
    int? blurRetryCount,
    int? focusMs,
    bool? afLockApplied,
    bool? aeLockApplied,
  }) {
    return ScannerDebugMetrics(
      sharpnessScore: sharpnessScore,
      glareRatio: glareRatio,
      localGlareRatio: localGlareRatio ?? this.localGlareRatio,
      glareZone: glareZone ?? this.glareZone,
      zoneGlareRatios: zoneGlareRatios ?? this.zoneGlareRatios,
      isBlurry: isBlurry,
      hasGlare: hasGlare,
      cardAutoCropped: cardAutoCropped,
      autoCropStrategy: autoCropStrategy,
      autoCropFallbackReason: autoCropFallbackReason,
      autoCropAreaFraction: autoCropAreaFraction,
      autoCropAspectRatio: autoCropAspectRatio,
      warpMinEdgeRatio: warpMinEdgeRatio,
      warpMinCornerAngleDeg: warpMinCornerAngleDeg,
      warpMaxCornerAngleDeg: warpMaxCornerAngleDeg,
      topCandidateContours: topCandidateContours,
      topStripSharpness: topStripSharpness,
      bottomStripSharpness: bottomStripSharpness,
      blMeanLuma: blMeanLuma,
      brMeanLuma: brMeanLuma,
      roiMeanLuma: roiMeanLuma,
      blIsDark: blIsDark,
      brIsDark: brIsDark,
      roiIsDark: roiIsDark,
      ocrPassSequence: ocrPassSequence,
      collectorNumberPass: collectorNumberPass,
      activeBottomPass: activeBottomPass,
      parserRepairs: parserRepairs,
      parsedName: parsedName,
      parsedNameSource: parsedNameSource,
      parsedNumber: parsedNumber,
      parsedSetCode: parsedSetCode,
      parsedRegulationMark: parsedRegulationMark,
      parsedHp: parsedHp,
      roiOcrTexts: roiOcrTexts,
      detectedBarcodes: detectedBarcodes,
      prepMs: prepMs,
      prepDecodeMs: prepDecodeMs,
      prepCropMs: prepCropMs,
      prepRoiMs: prepRoiMs,
      ocrMs: ocrMs,
      paddleOcrMs: paddleOcrMs,
      ocrPasses: ocrPasses,
      totalMs: totalMs,
      captureMs: captureMs ?? this.captureMs,
      blurRetryCount: blurRetryCount ?? this.blurRetryCount,
      focusMs: focusMs ?? this.focusMs,
      afLockApplied: afLockApplied ?? this.afLockApplied,
      aeLockApplied: aeLockApplied ?? this.aeLockApplied,
      statusNote: statusNote,
    );
  }
}
