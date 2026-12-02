import 'dart:io';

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
    emit(state.copyWith(isCameraReady: ready, clearFailure: true));
  }

  void reportFailure(ScannerFailure failure) {
    emit(state.copyWith(failure: failure, isCapturing: false));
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

  /// Processes a single high-resolution still photo captured via `takePicture`,
  /// deleting the raw full-res temp file immediately once preprocessing finishes.
  Future<void> captureAndExtract({
    required String photoPath,
    required Size viewportSize,
    int sensorOrientation = 90,
  }) async {
    if (state.isCapturing || !state.isCameraReady) {
      _deleteRawTempPhoto(photoPath);
      return;
    }

    emit(
      state.copyWith(
        isCapturing: true,
        clearNonBlockingHint: true,
        clearSavedDebugRoisPath: true,
        clearFailure: true,
      ),
    );

    try {
      final tempDir = await _tempDirectoryProvider();
      final guide = ScannerGuideGeometry.computeNormalizedGuideRect(
        viewportSize,
        state.mode,
      );

      final outcome = await _pipeline.processCapturedPhoto(
        CapturedPhotoInput(
          photoPath: photoPath,
          outputDirectoryPath: tempDir.path,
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
        ),
      );

      if (isClosed) {
        return;
      }

      _latestDebugSource = outcome.debugSource;
      await _hapticFeedback();
      if (isClosed) {
        return;
      }

      emit(
        state.copyWith(
          isCapturing: false,
          capturedData: outcome.extractedData,
          debugMetrics: outcome.debugMetrics,
          hasDebugSnapshots: true,
          clearNonBlockingHint: true,
          clearFailure: true,
        ),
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
          failure: failure,
        ),
      );
    } finally {
      _deleteRawTempPhoto(photoPath);
    }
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
