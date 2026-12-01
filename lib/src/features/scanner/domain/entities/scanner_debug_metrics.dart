class FieldVoteProgress {
  const FieldVoteProgress({
    required this.label,
    required this.bestValue,
    required this.votes,
    required this.windowSize,
  });

  final String label;
  final String? bestValue;
  final int votes;
  final int windowSize;
}

class ScannerDebugMetrics {
  const ScannerDebugMetrics({
    this.sharpnessScore = 0.0,
    this.glareRatio = 0.0,
    this.rejectedByBlurGate = false,
    this.rejectedByGlareGate = false,
    this.activeBottomPass,
    this.parsedName,
    this.parsedNumber,
    this.roiOcrTexts = const {},
    this.detectedBarcodes = const [],
    this.fieldVotes = const [],
    this.prepMs = 0,
    this.ocrMs = 0,
    this.ocrPasses = 0,
    this.latencyMs = 0,
    this.statusNote = 'Idle',
  });

  final double sharpnessScore;
  final double glareRatio;
  final bool rejectedByBlurGate;
  final bool rejectedByGlareGate;
  final String? activeBottomPass;
  final String? parsedName;
  final String? parsedNumber;
  final Map<String, String> roiOcrTexts;
  final List<String> detectedBarcodes;
  final List<FieldVoteProgress> fieldVotes;
  final int prepMs;
  final int ocrMs;
  final int ocrPasses;
  final int latencyMs;
  final String statusNote;
}
