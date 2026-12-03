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
    this.forcePaddleForBottom = false,
    this.isCapturing = false,
    this.captureStatus,
    this.debugMetrics = const ScannerDebugMetrics(),
    this.capturedData,
    this.selectedFinish = CardFinish.normal,
    this.nonBlockingHint,
    this.savedDebugRoisPath,
    this.hasDebugSnapshots = false,
    this.failure,
  });

  final ScanMode mode;
  final bool isCameraReady;
  final bool isFlashOn;
  final bool showDebugOverlay;
  final bool forcePaddleForBottom;
  final bool isCapturing;
  final String? captureStatus;
  final ScannerDebugMetrics debugMetrics;
  final ExtractedCardData? capturedData;
  final CardFinish selectedFinish;
  final String? nonBlockingHint;
  final String? savedDebugRoisPath;
  final bool hasDebugSnapshots;
  final ScannerFailure? failure;

  bool get isLocked => capturedData != null;

  ScannerState copyWith({
    ScanMode? mode,
    bool? isCameraReady,
    bool? isFlashOn,
    bool? showDebugOverlay,
    bool? forcePaddleForBottom,
    bool? isCapturing,
    String? captureStatus,
    bool clearCaptureStatus = false,
    ScannerDebugMetrics? debugMetrics,
    ExtractedCardData? capturedData,
    bool clearCapturedData = false,
    CardFinish? selectedFinish,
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
      forcePaddleForBottom: forcePaddleForBottom ?? this.forcePaddleForBottom,
      isCapturing: isCapturing ?? this.isCapturing,
      captureStatus: clearCaptureStatus
          ? null
          : (captureStatus ?? this.captureStatus),
      debugMetrics: debugMetrics ?? this.debugMetrics,
      capturedData:
          clearCapturedData ? null : (capturedData ?? this.capturedData),
      selectedFinish: selectedFinish ?? this.selectedFinish,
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
