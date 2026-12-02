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
    this.activeBottomPass,
    this.parsedName,
    this.parsedNumber,
    this.roiOcrTexts = const {},
    this.detectedBarcodes = const [],
    this.prepMs = 0,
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
  final String? activeBottomPass;
  final String? parsedName;
  final String? parsedNumber;
  final Map<String, String> roiOcrTexts;
  final List<String> detectedBarcodes;
  final int prepMs;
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
      activeBottomPass: activeBottomPass,
      parsedName: parsedName,
      parsedNumber: parsedNumber,
      roiOcrTexts: roiOcrTexts,
      detectedBarcodes: detectedBarcodes,
      prepMs: prepMs,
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
