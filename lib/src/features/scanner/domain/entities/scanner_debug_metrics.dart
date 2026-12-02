class ScannerDebugMetrics {
  const ScannerDebugMetrics({
    this.sharpnessScore = 0.0,
    this.glareRatio = 0.0,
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
    this.statusNote = 'Ready',
  });

  final double sharpnessScore;
  final double glareRatio;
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
  final String statusNote;
}
