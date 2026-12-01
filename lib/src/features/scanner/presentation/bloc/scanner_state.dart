import '../../domain/entities/extracted_card_data.dart';
import '../../domain/entities/scan_mode.dart';
import '../../domain/entities/scanner_debug_metrics.dart';
import '../../domain/entities/scanner_failure.dart';

class ScannerState {
  const ScannerState({
    this.mode = ScanMode.raw,
    this.isCameraReady = false,
    this.isFlashOn = false,
    this.showDebugOverlay = false,
    this.isProcessingFrame = false,
    this.debugMetrics = const ScannerDebugMetrics(),
    this.lockedData,
    this.selectedFinish = CardFinish.normal,
    this.consensusReason = '',
    this.nonBlockingHint,
    this.savedDebugRoisPath,
    this.hasDebugSnapshots = false,
    this.failure,
  });

  final ScanMode mode;
  final bool isCameraReady;
  final bool isFlashOn;
  final bool showDebugOverlay;
  final bool isProcessingFrame;
  final ScannerDebugMetrics debugMetrics;
  final ExtractedCardData? lockedData;
  final CardFinish selectedFinish;
  final String consensusReason;
  final String? nonBlockingHint;
  final String? savedDebugRoisPath;
  final bool hasDebugSnapshots;
  final ScannerFailure? failure;

  bool get isLocked => lockedData != null;

  ScannerState copyWith({
    ScanMode? mode,
    bool? isCameraReady,
    bool? isFlashOn,
    bool? showDebugOverlay,
    bool? isProcessingFrame,
    ScannerDebugMetrics? debugMetrics,
    ExtractedCardData? lockedData,
    bool clearLockedData = false,
    CardFinish? selectedFinish,
    String? consensusReason,
    String? nonBlockingHint,
    bool clearNonBlockingHint = false,
    String? savedDebugRoisPath,
    bool clearSavedDebugRoisPath = false,
    bool? hasDebugSnapshots,
    ScannerFailure? failure,
    bool clearFailure = false,
  }) {
    return ScannerState(
      mode: mode ?? this.mode,
      isCameraReady: isCameraReady ?? this.isCameraReady,
      isFlashOn: isFlashOn ?? this.isFlashOn,
      showDebugOverlay: showDebugOverlay ?? this.showDebugOverlay,
      isProcessingFrame: isProcessingFrame ?? this.isProcessingFrame,
      debugMetrics: debugMetrics ?? this.debugMetrics,
      lockedData: clearLockedData ? null : (lockedData ?? this.lockedData),
      selectedFinish: selectedFinish ?? this.selectedFinish,
      consensusReason: consensusReason ?? this.consensusReason,
      nonBlockingHint: clearNonBlockingHint
          ? null
          : (nonBlockingHint ?? this.nonBlockingHint),
      savedDebugRoisPath: clearSavedDebugRoisPath
          ? null
          : (savedDebugRoisPath ?? this.savedDebugRoisPath),
      hasDebugSnapshots: hasDebugSnapshots ?? this.hasDebugSnapshots,
      failure: clearFailure ? null : (failure ?? this.failure),
    );
  }
}
