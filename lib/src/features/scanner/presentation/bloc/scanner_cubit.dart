import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter_bloc/flutter_bloc.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

import '../../data/vision/frame_preprocessor.dart';
import '../../domain/entities/scan_mode.dart';
import '../../domain/entities/scanner_debug_metrics.dart';
import '../../domain/entities/scanner_failure.dart';
import '../../domain/services/card_scan_pipeline.dart';
import '../../domain/services/scan_consensus_tracker.dart';
import 'scanner_state.dart';

class ScannerCubit extends Cubit<ScannerState> {
  ScannerCubit({
    required this._pipeline,
    required this._consensusTracker,
    this._minFrameInterval = const Duration(milliseconds: 280),
    Future<void> Function()? hapticFeedback,
    Future<Directory> Function()? tempDirectoryProvider,
  })  : _hapticFeedback = hapticFeedback ?? HapticFeedback.mediumImpact,
        _tempDirectoryProvider = tempDirectoryProvider ?? getTemporaryDirectory,
        super(const ScannerState());

  final CardScanPipeline _pipeline;
  final ScanConsensusTracker _consensusTracker;
  final Duration _minFrameInterval;
  final Future<void> Function() _hapticFeedback;
  final Future<Directory> Function() _tempDirectoryProvider;

  bool _isInferenceActive = false;
  DateTime _lastProcessedAt = DateTime.fromMillisecondsSinceEpoch(0);
  bool _captureDebugSnapshotNextFrame = false;

  bool get captureDebugSnapshotNextFrame => _captureDebugSnapshotNextFrame;

  void setCameraReady(bool ready) {
    emit(state.copyWith(isCameraReady: ready, clearFailure: true));
  }

  void reportFailure(ScannerFailure failure) {
    emit(state.copyWith(failure: failure, isProcessingFrame: false));
  }

  void clearFailure() {
    emit(state.copyWith(clearFailure: true));
  }

  void setMode(ScanMode mode) {
    if (state.mode == mode) {
      return;
    }
    _consensusTracker.reset();
    _captureDebugSnapshotNextFrame = false;
    emit(
      state.copyWith(
        mode: mode,
        clearLockedData: true,
        clearNonBlockingHint: true,
        clearSavedDebugRoisPath: true,
        consensusReason: '',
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
    if (!next) {
      _captureDebugSnapshotNextFrame = false;
    }
    emit(
      state.copyWith(
        showDebugOverlay: next,
        clearSavedDebugRoisPath: !next,
      ),
    );
  }

  void selectFinish(CardFinish finish) {
    emit(state.copyWith(selectedFinish: finish));
  }

  void resumeScanning() {
    _consensusTracker.reset();
    emit(
      state.copyWith(
        clearLockedData: true,
        clearNonBlockingHint: true,
        selectedFinish: CardFinish.normal,
        consensusReason: '',
        clearFailure: true,
      ),
    );
  }

  /// Arm one-shot debug snapshot encoding for the next sharp camera frame so
  /// normal scanning with the debug overlay open incurs zero PNG overhead.
  void saveDebugRois() {
    _captureDebugSnapshotNextFrame = true;
    emit(
      state.copyWith(
        clearSavedDebugRoisPath: true,
        nonBlockingHint: 'Capturing debug ROIs on next sharp frame...',
        clearFailure: true,
      ),
    );
  }

  Future<String> _writeDebugArtifacts(DebugFrameArtifacts artifacts) async {
    final tempDir = await _tempDirectoryProvider();
    final ts = DateTime.now().millisecondsSinceEpoch;
    final outDir = Directory(p.join(tempDir.path, 'grail_debug_rois_$ts'));
    await outDir.create(recursive: true);

    if (artifacts.croppedCard != null) {
      final cardPng = await FramePreprocessor.encodeCroppedCardPng(
        artifacts.croppedCard!,
      );
      await File(p.join(outDir.path, 'cropped_card.png')).writeAsBytes(
        cardPng,
        flush: true,
      );
    }

    for (final entry in artifacts.roiPngs.entries) {
      await File(p.join(outDir.path, entry.key)).writeAsBytes(
        entry.value,
        flush: true,
      );
    }

    return outDir.path;
  }

  /// Evaluates a single frame if not already processing or locked, enforcing
  /// throttling without queuing frames.
  Future<void> processCameraFrame(RawFrameInput Function() frameBuilder) async {
    if (_isInferenceActive || state.isLocked || !state.isCameraReady) {
      return;
    }

    final now = DateTime.now();
    if (now.difference(_lastProcessedAt) < _minFrameInterval) {
      return;
    }

    _isInferenceActive = true;
    _lastProcessedAt = now;
    emit(state.copyWith(isProcessingFrame: true));

    try {
      final captureSnapshot = _captureDebugSnapshotNextFrame;
      final builtInput = frameBuilder();
      final frameInput = captureSnapshot
          ? builtInput.copyWith(captureDebugSnapshot: true)
          : builtInput;

      final outcome = await _pipeline.processFrame(frameInput);

      if (isClosed) {
        return;
      }

      String? savedPath;
      if (captureSnapshot && outcome.debugArtifacts != null) {
        _captureDebugSnapshotNextFrame = false;
        savedPath = await _writeDebugArtifacts(outcome.debugArtifacts!);
        if (isClosed) {
          return;
        }
      }

      if (outcome.extractionResult == null) {
        emit(
          state.copyWith(
            isProcessingFrame: false,
            debugMetrics: outcome.debugMetrics,
            nonBlockingHint: outcome.nonBlockingHint,
            clearNonBlockingHint: outcome.nonBlockingHint == null,
            savedDebugRoisPath: savedPath,
            clearFailure: true,
          ),
        );
        return;
      }

      final decision = _consensusTracker.recordFrame(outcome.extractionResult!);
      final metricsWithVotes = ScannerDebugMetrics(
        sharpnessScore: outcome.debugMetrics.sharpnessScore,
        glareRatio: outcome.debugMetrics.glareRatio,
        rejectedByBlurGate: outcome.debugMetrics.rejectedByBlurGate,
        rejectedByGlareGate: outcome.debugMetrics.rejectedByGlareGate,
        activeBottomPass: outcome.debugMetrics.activeBottomPass,
        parsedName: outcome.debugMetrics.parsedName,
        parsedNumber: outcome.debugMetrics.parsedNumber,
        roiOcrTexts: outcome.debugMetrics.roiOcrTexts,
        detectedBarcodes: outcome.debugMetrics.detectedBarcodes,
        fieldVotes: decision.fieldVotes,
        prepMs: outcome.debugMetrics.prepMs,
        ocrMs: outcome.debugMetrics.ocrMs,
        ocrPasses: outcome.debugMetrics.ocrPasses,
        latencyMs: outcome.debugMetrics.latencyMs,
        statusNote: outcome.debugMetrics.statusNote,
      );

      if (decision.isLocked) {
        String? jpegPath;
        final sharpestCard = decision.sharpestCroppedCard;
        if (sharpestCard != null) {
          final jpegBytes = await FramePreprocessor.encodeCroppedCardJpeg(
            sharpestCard,
          );
          final tempDir = await _tempDirectoryProvider();
          final ts = DateTime.now().millisecondsSinceEpoch;
          final file = File(p.join(tempDir.path, 'grail_card_$ts.jpg'));
          await file.writeAsBytes(jpegBytes, flush: true);
          jpegPath = file.path;
        }

        await _hapticFeedback();
        if (isClosed) {
          return;
        }

        emit(
          state.copyWith(
            isProcessingFrame: false,
            debugMetrics: metricsWithVotes,
            lockedData: decision.extractedData.copyWith(
              croppedCardJpegPath: jpegPath,
            ),
            consensusReason: decision.reason,
            savedDebugRoisPath: savedPath,
            clearNonBlockingHint: true,
            clearFailure: true,
          ),
        );
      } else {
        emit(
          state.copyWith(
            isProcessingFrame: false,
            debugMetrics: metricsWithVotes,
            consensusReason: decision.reason,
            savedDebugRoisPath: savedPath,
            clearNonBlockingHint: true,
            clearFailure: true,
          ),
        );
      }
    } catch (error) {
      if (isClosed) {
        return;
      }
      final failure = error is ScannerFailure
          ? error
          : ScannerFailure(
              kind: ScannerFailureKind.unknown,
              message: 'Scan frame processing failed: $error',
              cause: error,
            );
      emit(
        state.copyWith(
          isProcessingFrame: false,
          failure: failure,
        ),
      );
    } finally {
      _isInferenceActive = false;
    }
  }
}
