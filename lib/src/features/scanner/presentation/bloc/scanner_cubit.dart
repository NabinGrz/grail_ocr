import 'dart:io';
import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_bloc/flutter_bloc.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

import '../../data/vision/frame_preprocessor.dart';
import '../../domain/entities/extracted_card_data.dart';
import '../../domain/entities/scan_mode.dart';
import '../../domain/entities/scanner_debug_metrics.dart';
import '../../domain/entities/scanner_failure.dart';
import '../../domain/entities/scanner_guide_geometry.dart';
import '../../domain/services/card_scan_pipeline.dart';
import 'scanner_state.dart';

/// Maximum total frames captured in a best-of-N blur retry sequence.
const int kMaxBlurCaptureAttempts = 3;

/// Delay between blurry frame retries to let hand jitter settle.
const int kBlurRetakeDelayMs = 150;

class BestFrameSelection {
  const BestFrameSelection({
    required this.rawPhotoPath,
    required this.input,
    required this.preprocessed,
    required this.prepMs,
    required this.blurRetryCount,
    required this.captureMs,
    required this.focusMs,
    this.afLockApplied,
    this.aeLockApplied,
  });

  final String rawPhotoPath;
  final CapturedPhotoInput input;
  final PreprocessedPhotoResult preprocessed;
  final int prepMs;
  final int blurRetryCount;
  final int captureMs;
  final int focusMs;
  final bool? afLockApplied;
  final bool? aeLockApplied;
}

class ScannerCubit extends Cubit<ScannerState> {
  ScannerCubit({
    required this._pipeline,
    Future<void> Function()? hapticFeedback,
    Future<Directory> Function()? tempDirectoryProvider,
  })  : _hapticFeedback = hapticFeedback ?? HapticFeedback.mediumImpact,
        _tempDirectoryProvider = tempDirectoryProvider ?? getTemporaryDirectory,
        super(const ScannerState());

  final CardScanPipeline _pipeline;
  final Future<void> Function() _hapticFeedback;
  final Future<Directory> Function() _tempDirectoryProvider;

  CaptureDebugSource? _latestDebugSource;

  void setCameraReady(bool ready) {
    emit(
      state.copyWith(
        isCameraReady: ready,
        isCapturing: ready ? null : false,
        clearCaptureStatus: !ready,
        clearFailure: true,
      ),
    );
  }

  void reportFailure(ScannerFailure failure) {
    emit(
      state.copyWith(
        failure: failure,
        isCapturing: false,
        clearCaptureStatus: true,
      ),
    );
  }

  void clearFailure() {
    emit(state.copyWith(clearFailure: true));
  }

  void setMode(ScanMode mode) {
    if (state.mode == mode) {
      return;
    }
    _latestDebugSource = null;
    emit(
      state.copyWith(
        mode: mode,
        clearCapturedData: true,
        clearNonBlockingHint: true,
        clearSavedDebugRoisPath: true,
        hasDebugSnapshots: false,
        debugMetrics: const ScannerDebugMetrics(),
        clearFailure: true,
      ),
    );
  }

  void setFlashEnabled(bool enabled) {
    emit(state.copyWith(isFlashOn: enabled));
  }

  void toggleDebugOverlay() {
    final next = !state.showDebugOverlay;
    emit(
      state.copyWith(
        showDebugOverlay: next,
        hasDebugSnapshots: _latestDebugSource != null,
        clearSavedDebugRoisPath: !next,
      ),
    );
  }

  void toggleForcePaddleForBottom() {
    emit(state.copyWith(forcePaddleForBottom: !state.forcePaddleForBottom));
  }

  void selectFinish(CardFinish finish) {
    emit(state.copyWith(selectedFinish: finish));
  }

  void retakeCapture() {
    emit(
      state.copyWith(
        clearCapturedData: true,
        clearNonBlockingHint: true,
        selectedFinish: CardFinish.normal,
        clearFailure: true,
      ),
    );
  }

  void confirmCapture(ExtractedCardData confirmedData) {
    emit(
      state.copyWith(
        clearCapturedData: true,
        selectedFinish: CardFinish.normal,
        nonBlockingHint:
            'Confirmed: ${confirmedData.extracted.cardName.value ?? "Card"} '
            '(${confirmedData.extracted.collectorNumber.value ?? confirmedData.graded?.certNumber.value ?? "—"})',
        clearFailure: true,
      ),
    );
  }

  /// Marks a capture session as in-flight before `takePicture` runs so
  /// double-taps cannot overlap camera hardware requests.
  bool beginCapture({String status = 'Capturing...'}) {
    if (state.isCapturing || !state.isCameraReady) {
      return false;
    }
    emit(
      state.copyWith(
        isCapturing: true,
        captureStatus: status,
        clearNonBlockingHint: true,
        clearSavedDebugRoisPath: true,
        clearFailure: true,
      ),
    );
    return true;
  }

  void updateCaptureStatus(String status) {
    if (!state.isCapturing || isClosed) {
      return;
    }
    emit(state.copyWith(captureStatus: status));
  }

  void cancelCapture() {
    if (!state.isCapturing || isClosed) {
      return;
    }
    emit(
      state.copyWith(
        isCapturing: false,
        clearCaptureStatus: true,
      ),
    );
  }

  /// Processes a single high-resolution still photo captured via `takePicture`,
  /// deleting the raw full-res temp file immediately once preprocessing finishes.
  Future<void> captureAndExtract({
    required String photoPath,
    required Size viewportSize,
    int sensorOrientation = 90,
    bool fromActiveCaptureSession = false,
    int focusMs = 0,
    bool? afLockApplied,
    bool? aeLockApplied,
  }) async {
    if ((!fromActiveCaptureSession && state.isCapturing) ||
        !state.isCameraReady) {
      _deleteRawTempPhoto(photoPath);
      return;
    }

    emit(
      state.copyWith(
        isCapturing: true,
        captureStatus: 'Extracting...',
        clearNonBlockingHint: true,
        clearSavedDebugRoisPath: true,
        clearFailure: true,
      ),
    );

    try {
      final tempDir = await _tempDirectoryProvider();
      final input = _buildCapturedPhotoInput(
        photoPath: photoPath,
        outputDirectoryPath: tempDir.path,
        viewportSize: viewportSize,
        sensorOrientation: sensorOrientation,
      );

      final outcome = await _pipeline.processCapturedPhoto(input);

      await _emitExtractionOutcome(
        outcome,
        focusMs: focusMs,
        afLockApplied: afLockApplied,
        aeLockApplied: aeLockApplied,
      );
    } catch (error) {
      if (isClosed) {
        return;
      }
      final failure = error is ScannerFailure
          ? error
          : ScannerFailure(
              kind: ScannerFailureKind.unknown,
              message: 'Photo capture extraction failed: $error',
              cause: error,
            );
      emit(
        state.copyWith(
          isCapturing: false,
          clearCaptureStatus: true,
          failure: failure,
        ),
      );
    } finally {
      _deleteRawTempPhoto(photoPath);
    }
  }

  /// Captures up to [maxAttempts] frames, preprocessing each to check
  /// sharpness and stopping early as soon as a non-blurry frame is found.
  /// Discarded raw and cropped JPEGs are deleted immediately and in `finally`.
  Future<BestFrameSelection?> acquireBestFrame({
    required Future<String?> Function() capturePhoto,
    required Size viewportSize,
    int sensorOrientation = 90,
    int maxAttempts = kMaxBlurCaptureAttempts,
    Duration retryDelay = const Duration(milliseconds: kBlurRetakeDelayMs),
    Future<void> Function(Duration)? delay,
    Stopwatch? captureWatch,
    int focusMs = 0,
    bool? afLockApplied,
    bool? aeLockApplied,
  }) async {
    final watch = captureWatch ?? (Stopwatch()..start());
    final wait = delay ?? Future<void>.delayed;
    final effectiveMaxAttempts = math.max(1, maxAttempts);
    final tempDir = await _tempDirectoryProvider();

    BestFrameSelection? best;
    String? pendingRawPath;
    PreprocessedPhotoResult? pendingPreprocessed;
    var attemptsMade = 0;
    var transferred = false;

    try {
      for (var attempt = 1; attempt <= effectiveMaxAttempts; attempt++) {
        if (isClosed || !state.isCameraReady || !state.isCapturing) {
          return null;
        }
        if (attempt > 1) {
          updateCaptureStatus(
            'Blurry - retrying ($attempt/$effectiveMaxAttempts)...',
          );
          await wait(retryDelay);
          if (isClosed || !state.isCameraReady || !state.isCapturing) {
            return null;
          }
        }

        final photoPath = await capturePhoto();
        if (photoPath == null) {
          return null;
        }
        pendingRawPath = photoPath;
        if (isClosed || !state.isCameraReady || !state.isCapturing) {
          return null;
        }

        final input = _buildCapturedPhotoInput(
          photoPath: photoPath,
          outputDirectoryPath: tempDir.path,
          viewportSize: viewportSize,
          sensorOrientation: sensorOrientation,
        );
        final prepWatch = Stopwatch()..start();
        final preprocessed = await _pipeline.preprocessPhoto(input);
        prepWatch.stop();
        pendingPreprocessed = preprocessed;

        if (isClosed || !state.isCameraReady || !state.isCapturing) {
          return null;
        }

        attemptsMade = attempt;
        final candidate = BestFrameSelection(
          rawPhotoPath: photoPath,
          input: input,
          preprocessed: preprocessed,
          prepMs: prepWatch.elapsedMilliseconds,
          blurRetryCount: 0,
          captureMs: 0,
          focusMs: focusMs,
          afLockApplied: afLockApplied,
          aeLockApplied: aeLockApplied,
        );
        pendingRawPath = null;
        pendingPreprocessed = null;

        if (best == null) {
          best = candidate;
        } else if (preprocessed.sharpnessScore >
            best.preprocessed.sharpnessScore) {
          discardBestFrame(best);
          best = candidate;
        } else {
          discardBestFrame(candidate);
        }

        if (!preprocessed.isBlurry) {
          break;
        }
      }

      if (best == null) {
        return null;
      }

      watch.stop();
      final selected = BestFrameSelection(
        rawPhotoPath: best.rawPhotoPath,
        input: best.input,
        preprocessed: best.preprocessed,
        prepMs: best.prepMs,
        blurRetryCount: math.max(0, attemptsMade - 1),
        captureMs: watch.elapsedMilliseconds,
        focusMs: focusMs,
        afLockApplied: afLockApplied,
        aeLockApplied: aeLockApplied,
      );
      transferred = true;
      return selected;
    } finally {
      if (pendingRawPath != null) {
        _deleteRawTempPhoto(pendingRawPath);
      }
      final pendingCroppedPath = pendingPreprocessed?.croppedCardJpegPath;
      if (pendingCroppedPath != null) {
        _deleteRawTempPhoto(pendingCroppedPath);
      }
      if (!transferred && best != null) {
        discardBestFrame(best);
      }
    }
  }

  /// Runs OCR once on the winning [selection] and always cleans up its raw
  /// temp JPEG in `finally`.
  Future<void> extractBestFrame(BestFrameSelection selection) async {
    if (isClosed || !state.isCameraReady) {
      discardBestFrame(selection);
      cancelCapture();
      return;
    }

    try {
      updateCaptureStatus('Extracting...');

      final outcome = await _pipeline.processPreprocessedPhoto(
        preprocessed: selection.preprocessed,
        input: selection.input,
        prepMs: selection.prepMs,
        blurRetryCount: selection.blurRetryCount,
        captureMs: selection.captureMs,
      );

      await _emitExtractionOutcome(
        outcome,
        focusMs: selection.focusMs,
        afLockApplied: selection.afLockApplied,
        aeLockApplied: selection.aeLockApplied,
      );
    } catch (error) {
      if (isClosed) {
        return;
      }
      final failure = error is ScannerFailure
          ? error
          : ScannerFailure(
              kind: ScannerFailureKind.unknown,
              message: 'Photo capture extraction failed: $error',
              cause: error,
            );
      emit(
        state.copyWith(
          isCapturing: false,
          clearCaptureStatus: true,
          failure: failure,
        ),
      );
    } finally {
      _deleteRawTempPhoto(selection.rawPhotoPath);
    }
  }

  /// Captures up to [maxAttempts] frames, picks the sharpest frame (stopping
  /// early once a frame is sharp), and runs OCR once on the winner.
  Future<void> captureAndExtractBestOf({
    required Future<String?> Function() capturePhoto,
    required Size viewportSize,
    int sensorOrientation = 90,
    int maxAttempts = kMaxBlurCaptureAttempts,
    Duration retryDelay = const Duration(milliseconds: kBlurRetakeDelayMs),
    Future<void> Function(Duration)? delay,
    int focusMs = 0,
    bool? afLockApplied,
    bool? aeLockApplied,
  }) async {
    final captureWatch = Stopwatch()..start();
    if (!beginCapture(status: 'Capturing...')) {
      return;
    }

    BestFrameSelection? selection;
    try {
      selection = await acquireBestFrame(
        capturePhoto: capturePhoto,
        viewportSize: viewportSize,
        sensorOrientation: sensorOrientation,
        maxAttempts: maxAttempts,
        retryDelay: retryDelay,
        delay: delay,
        captureWatch: captureWatch,
        focusMs: focusMs,
        afLockApplied: afLockApplied,
        aeLockApplied: aeLockApplied,
      );
      if (selection == null || isClosed || !state.isCameraReady) {
        cancelCapture();
        return;
      }
      final readySelection = selection;
      selection = null;
      await extractBestFrame(readySelection);
    } catch (error) {
      cancelCapture();
      if (!isClosed) {
        final failure = error is ScannerFailure
            ? error
            : ScannerFailure(
                kind: ScannerFailureKind.unknown,
                message: 'Photo capture extraction failed: $error',
                cause: error,
              );
        reportFailure(failure);
      }
    } finally {
      if (selection != null) {
        discardBestFrame(selection);
        selection = null;
      }
    }
  }

  void discardBestFrame(BestFrameSelection selection) {
    _deleteRawTempPhoto(selection.rawPhotoPath);
    final croppedPath = selection.preprocessed.croppedCardJpegPath;
    if (croppedPath != null) {
      _deleteRawTempPhoto(croppedPath);
    }
  }

  CapturedPhotoInput _buildCapturedPhotoInput({
    required String photoPath,
    required String outputDirectoryPath,
    required Size viewportSize,
    required int sensorOrientation,
  }) {
    final guide = ScannerGuideGeometry.computeNormalizedGuideRect(
      viewportSize,
      state.mode,
    );
    return CapturedPhotoInput(
      photoPath: photoPath,
      outputDirectoryPath: outputDirectoryPath,
      previewAspectRatio: viewportSize.width / viewportSize.height,
      normalizedGuide: NormalizedRect(
        left: guide.left,
        top: guide.top,
        width: guide.width,
        height: guide.height,
      ),
      mode: state.mode,
      sensorOrientation: sensorOrientation,
      forcePaddleForBottom: state.forcePaddleForBottom,
    );
  }

  Future<void> _emitExtractionOutcome(
    CapturePipelineOutcome outcome, {
    required int focusMs,
    required bool? afLockApplied,
    required bool? aeLockApplied,
  }) async {
    if (isClosed) {
      return;
    }

    _latestDebugSource = outcome.debugSource;
    await _hapticFeedback();
    if (isClosed) {
      return;
    }

    final finalMetrics = outcome.debugMetrics.copyWith(
      focusMs: focusMs,
      afLockApplied: afLockApplied,
      aeLockApplied: aeLockApplied,
    );

    if (kDebugMode) {
      final zonesCsv = finalMetrics.zoneGlareRatios.entries
          .map((e) => '${e.key}=${e.value.toStringAsFixed(4)}')
          .join(';');
      debugPrint(
        'GRAIL_SCAN,${outcome.extractedData.mode.name},'
        '${finalMetrics.sharpnessScore.toStringAsFixed(2)},'
        '${finalMetrics.glareRatio.toStringAsFixed(4)},'
        '$zonesCsv,'
        '${finalMetrics.blurRetryCount},'
        '${finalMetrics.afLockApplied},'
        '${finalMetrics.aeLockApplied},'
        '${finalMetrics.focusMs},'
        '${finalMetrics.captureMs}',
      );
    }

    emit(
      state.copyWith(
        isCapturing: false,
        clearCaptureStatus: true,
        capturedData: outcome.extractedData,
        debugMetrics: finalMetrics,
        hasDebugSnapshots: true,
        clearNonBlockingHint: true,
        clearFailure: true,
      ),
    );
  }

  Future<void> saveDebugRois() async {
    final source = _latestDebugSource;
    if (source == null) {
      emit(
        state.copyWith(
          nonBlockingHint: 'Capture a card photo first to save debug ROIs.',
        ),
      );
      return;
    }

    try {
      final pngMap = await FramePreprocessor.encodeDebugRoiPngs(
        croppedCard: source.croppedCard,
        mode: source.mode,
        topStrip: source.topStrip,
        bottomLeftCorner: source.bottomLeftCorner,
        bottomRightCorner: source.bottomRightCorner,
        roiTriPass: source.roiTriPass,
      );
      final tempDir = await _tempDirectoryProvider();
      final ts = DateTime.now().millisecondsSinceEpoch;
      final outDir = Directory(p.join(tempDir.path, 'grail_debug_rois_$ts'));
      await outDir.create(recursive: true);

      for (final entry in pngMap.entries) {
        await File(p.join(outDir.path, entry.key)).writeAsBytes(
          entry.value,
          flush: true,
        );
      }

      if (!isClosed) {
        emit(
          state.copyWith(
            savedDebugRoisPath: outDir.path,
            clearFailure: true,
          ),
        );
      }
    } catch (error) {
      if (!isClosed) {
        emit(
          state.copyWith(
            failure: ScannerFailure(
              kind: ScannerFailureKind.unknown,
              message: 'Failed to save debug ROIs: $error',
              cause: error,
            ),
          ),
        );
      }
    }
  }

  void _deleteRawTempPhoto(String photoPath) {
    try {
      final file = File(photoPath);
      if (file.existsSync()) {
        file.deleteSync();
      }
    } catch (_) {
      // Best-effort cleanup of raw temporary camera photo.
    }
  }
}
