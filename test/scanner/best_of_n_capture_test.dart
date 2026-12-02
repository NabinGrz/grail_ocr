import 'dart:io';
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart' show Offset, Size;
import 'package:flutter_test/flutter_test.dart';
import 'package:grail_ocr/src/features/scanner/data/vision/frame_preprocessor.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/extracted_card_data.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/ocr_text_block.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/scanner_debug_metrics.dart';
import 'package:grail_ocr/src/features/scanner/domain/services/card_scan_pipeline.dart';
import 'package:grail_ocr/src/features/scanner/domain/services/on_device_vision_engine.dart';
import 'package:grail_ocr/src/features/scanner/presentation/bloc/scanner_cubit.dart';
import 'package:grail_ocr/src/features/scanner/presentation/camera/camera_capture_session.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

class _StubVisionEngine implements OnDeviceVisionEngine {
  _StubVisionEngine(this.onRecognize);

  final List<OcrTextBlock> Function(int callIndex) onRecognize;
  int ocrCallCount = 0;

  @override
  Future<List<OcrTextBlock>> recognizeText(VisionImagePayload image) async {
    return onRecognize(ocrCallCount++);
  }

  @override
  Future<List<String>> detectBarcodes(VisionImagePayload image) async =>
      const [];

  @override
  Future<void> dispose() async {}
}

class _CountingPipeline extends CardScanPipeline {
  _CountingPipeline({required super.visionEngine})
      : super(preprocessor: const FramePreprocessor());

  int preprocessCount = 0;
  int ocrPipelineCount = 0;
  PreprocessedPhotoResult? lastOcrPreprocessed;
  void Function()? onOcrStart;

  @override
  Future<PreprocessedPhotoResult> preprocessPhoto(CapturedPhotoInput input) {
    preprocessCount++;
    return super.preprocessPhoto(input);
  }

  @override
  Future<CapturePipelineOutcome> processPreprocessedPhoto({
    required PreprocessedPhotoResult preprocessed,
    required CapturedPhotoInput input,
    required int prepMs,
    int blurRetryCount = 0,
    int captureMs = 0,
  }) {
    onOcrStart?.call();
    ocrPipelineCount++;
    lastOcrPreprocessed = preprocessed;
    return super.processPreprocessedPhoto(
      preprocessed: preprocessed,
      input: input,
      prepMs: prepMs,
      blurRetryCount: blurRetryCount,
      captureMs: captureMs,
    );
  }
}

class _FakeCameraLockTarget implements CameraFocusLockTarget {
  final List<String> events = <String>[];

  @override
  Future<void> setFocusPoint(Offset point) async {
    events.add('setFocusPoint');
  }

  @override
  Future<void> setExposurePoint(Offset point) async {
    events.add('setExposurePoint');
  }

  @override
  Future<void> setFocusMode(FocusMode mode) async {
    events.add('focus:${mode.name}');
  }

  @override
  Future<void> setExposureMode(ExposureMode mode) async {
    events.add('exposure:${mode.name}');
  }
}

Uint8List _buildSyntheticJpeg({
  int width = 1080,
  int height = 1920,
  int darkLuma = 40,
  int lightLuma = 180,
  int checkerStep = 8,
  bool flatBlur = false,
}) {
  final bytes = Uint8List(width * height);
  if (flatBlur) {
    bytes.fillRange(0, bytes.length, darkLuma);
  } else {
    for (var r = 0; r < height; r++) {
      for (var c = 0; c < width; c++) {
        bytes[r * width + c] =
            ((r ~/ checkerStep + c ~/ checkerStep) % 2 == 0)
                ? darkLuma
                : lightLuma;
      }
    }
  }
  final gray = cv.Mat.fromList(height, width, cv.MatType.CV_8UC1, bytes);
  final bgr = cv.cvtColor(gray, cv.COLOR_GRAY2BGR);
  try {
    final (ok, encoded) = cv.imencode('.jpg', bgr);
    if (!ok) {
      throw StateError('Failed to encode synthetic JPEG');
    }
    return encoded;
  } finally {
    bgr.dispose();
    gray.dispose();
  }
}

List<OcrTextBlock> _rawSuccessOcr(int callIdx) {
  if (callIdx == 0) {
    return const [
      OcrTextBlock(
        text: 'Pikachu',
        left: 0.1,
        top: 0.2,
        width: 0.3,
        height: 0.4,
      ),
    ];
  }
  return const [
    OcrTextBlock(
      text: 'G SV1 EN 025/198',
      left: 0.1,
      top: 0.3,
      width: 0.5,
      height: 0.3,
    ),
  ];
}

List<File> _croppedJpegsIn(Directory dir) => dir
    .listSync()
    .whereType<File>()
    .where((f) => f.path.contains('grail_card_'))
    .toList();

void main() {
  group('Checkpoint C — Best-of-N Blur Retry', () {
    test('sharp first frame captures once, skips retries, and runs OCR once', () async {
      final tempDir = await Directory.systemTemp.createTemp('grail_c_sharp_');
      addTearDown(() async {
        if (await tempDir.exists()) {
          await tempDir.delete(recursive: true);
        }
      });

      final pipeline = _CountingPipeline(
        visionEngine: _StubVisionEngine(_rawSuccessOcr),
      );
      final cubit = ScannerCubit(
        pipeline: pipeline,
        hapticFeedback: () async {},
        tempDirectoryProvider: () async => tempDir,
      );
      addTearDown(cubit.close);
      cubit.setCameraReady(true);

      var captures = 0;
      final rawFile = File('${tempDir.path}/raw_1.jpg');

      await cubit.captureAndExtractBestOf(
        viewportSize: const Size(390, 844),
        delay: (_) async {},
        capturePhoto: () async {
          captures++;
          await rawFile.writeAsBytes(_buildSyntheticJpeg());
          return rawFile.path;
        },
      );

      expect(captures, 1);
      expect(pipeline.preprocessCount, 1);
      expect(pipeline.ocrPipelineCount, 1);
      expect(await rawFile.exists(), isFalse);
      expect(_croppedJpegsIn(tempDir).length, 1);

      final data = cubit.state.capturedData!;
      expect(data.captureMetrics.isBlurry, isFalse);
      expect(data.captureMetrics.blurRetryCount, 0);
      expect(data.readyForValidation, isTrue);
      expect(cubit.state.debugMetrics.blurRetryCount, 0);
    });

    test('blurry then sharp stops early on attempt 2, cleans up attempt 1 files, and runs OCR once', () async {
      final tempDir = await Directory.systemTemp.createTemp('grail_c_retry_');
      addTearDown(() async {
        if (await tempDir.exists()) {
          await tempDir.delete(recursive: true);
        }
      });

      final pipeline = _CountingPipeline(
        visionEngine: _StubVisionEngine(_rawSuccessOcr),
      );
      final cubit = ScannerCubit(
        pipeline: pipeline,
        hapticFeedback: () async {},
        tempDirectoryProvider: () async => tempDir,
      );
      addTearDown(cubit.close);
      cubit.setCameraReady(true);

      final statuses = <String?>[];
      final sub = cubit.stream.listen((s) {
        if (s.captureStatus != null) {
          statuses.add(s.captureStatus);
        }
      });
      addTearDown(sub.cancel);

      final rawFiles = [
        File('${tempDir.path}/raw_1.jpg'),
        File('${tempDir.path}/raw_2.jpg'),
        File('${tempDir.path}/raw_3.jpg'),
      ];
      var captures = 0;

      await cubit.captureAndExtractBestOf(
        viewportSize: const Size(390, 844),
        delay: (_) async {},
        capturePhoto: () async {
          final idx = captures++;
          final file = rawFiles[idx];
          // Attempt 1 is flat blurry; Attempt 2 is sharp.
          await file.writeAsBytes(
            _buildSyntheticJpeg(flatBlur: idx == 0),
          );
          return file.path;
        },
      );

      expect(captures, 2);
      expect(pipeline.preprocessCount, 2);
      expect(pipeline.ocrPipelineCount, 1);
      expect(pipeline.lastOcrPreprocessed?.isBlurry, isFalse);

      // Both raw files deleted; only winning cropped JPEG remains.
      expect(await rawFiles[0].exists(), isFalse);
      expect(await rawFiles[1].exists(), isFalse);
      expect(_croppedJpegsIn(tempDir).length, 1);

      expect(statuses, contains('Blurry - retrying (2/3)...'));
      expect(statuses, contains('Extracting...'));

      final data = cubit.state.capturedData!;
      expect(data.captureMetrics.isBlurry, isFalse);
      expect(data.captureMetrics.blurRetryCount, 1);
      expect(data.readyForValidation, isTrue);
      expect(cubit.state.debugMetrics.blurRetryCount, 1);
    });

    test('all blurry frames picks highest sharpness, keeps blur warning, and cleans up losers', () async {
      final tempDir = await Directory.systemTemp.createTemp('grail_c_allblur_');
      addTearDown(() async {
        if (await tempDir.exists()) {
          await tempDir.delete(recursive: true);
        }
      });

      final pipeline = _CountingPipeline(
        visionEngine: _StubVisionEngine(_rawSuccessOcr),
      );
      final cubit = ScannerCubit(
        pipeline: pipeline,
        hapticFeedback: () async {},
        tempDirectoryProvider: () async => tempDir,
      );
      addTearDown(cubit.close);
      cubit.setCameraReady(true);

      final rawFiles = [
        File('${tempDir.path}/raw_1.jpg'),
        File('${tempDir.path}/raw_2.jpg'),
        File('${tempDir.path}/raw_3.jpg'),
      ];
      var captures = 0;

      await cubit.captureAndExtractBestOf(
        viewportSize: const Size(390, 844),
        delay: (_) async {},
        capturePhoto: () async {
          final idx = captures++;
          final file = rawFiles[idx];
          // Attempt 1 & 3: flat blur (sharpness ~0).
          // Attempt 2: subtle low-contrast pattern -> still blurry (<40) but sharpest.
          final bytes = idx == 1
              ? _buildSyntheticJpeg(
                  darkLuma: 100,
                  lightLuma: 112,
                  checkerStep: 24,
                )
              : _buildSyntheticJpeg(flatBlur: true);
          await file.writeAsBytes(bytes);
          return file.path;
        },
      );

      expect(captures, 3);
      expect(pipeline.preprocessCount, 3);
      expect(pipeline.ocrPipelineCount, 1);

      for (final f in rawFiles) {
        expect(await f.exists(), isFalse);
      }
      final remainingCropped = _croppedJpegsIn(tempDir);
      expect(remainingCropped.length, 1);

      final data = cubit.state.capturedData!;
      expect(data.captureMetrics.isBlurry, isTrue);
      expect(data.captureMetrics.sharpnessScore, greaterThan(0.5));
      expect(data.captureMetrics.sharpnessScore, lessThan(kDefaultSharpnessThreshold));
      expect(data.captureMetrics.blurRetryCount, 2);
      expect(data.readyForValidation, isFalse);
      expect(data.croppedCardJpegPath, remainingCropped.single.path);
    });

    test('cleans up prior candidate raw and cropped JPEGs if capture throws mid-retry', () async {
      final tempDir = await Directory.systemTemp.createTemp('grail_c_throw_');
      addTearDown(() async {
        if (await tempDir.exists()) {
          await tempDir.delete(recursive: true);
        }
      });

      final pipeline = _CountingPipeline(
        visionEngine: _StubVisionEngine(_rawSuccessOcr),
      );
      final cubit = ScannerCubit(
        pipeline: pipeline,
        hapticFeedback: () async {},
        tempDirectoryProvider: () async => tempDir,
      );
      addTearDown(cubit.close);
      cubit.setCameraReady(true);

      final raw1 = File('${tempDir.path}/raw_1.jpg');
      var captures = 0;

      await cubit.captureAndExtractBestOf(
        viewportSize: const Size(390, 844),
        delay: (_) async {},
        capturePhoto: () async {
          captures++;
          if (captures == 1) {
            await raw1.writeAsBytes(_buildSyntheticJpeg(flatBlur: true));
            return raw1.path;
          }
          throw StateError('camera hardware disconnected');
        },
      );

      expect(captures, 2);
      expect(pipeline.ocrPipelineCount, 0);
      expect(await raw1.exists(), isFalse);
      expect(_croppedJpegsIn(tempDir), isEmpty);
      expect(cubit.state.isCapturing, isFalse);
      expect(cubit.state.captureStatus, isNull);
      expect(cubit.state.failure, isNotNull);
    });

    test('cleans up temp files and skips OCR if camera pauses/disposes mid-retry', () async {
      final tempDir = await Directory.systemTemp.createTemp('grail_c_cancel_');
      addTearDown(() async {
        if (await tempDir.exists()) {
          await tempDir.delete(recursive: true);
        }
      });

      final pipeline = _CountingPipeline(
        visionEngine: _StubVisionEngine(_rawSuccessOcr),
      );
      final cubit = ScannerCubit(
        pipeline: pipeline,
        hapticFeedback: () async {},
        tempDirectoryProvider: () async => tempDir,
      );
      addTearDown(cubit.close);
      cubit.setCameraReady(true);

      final raw1 = File('${tempDir.path}/raw_1.jpg');
      final raw2 = File('${tempDir.path}/raw_2.jpg');
      var captures = 0;

      await cubit.captureAndExtractBestOf(
        viewportSize: const Size(390, 844),
        delay: (_) async {},
        capturePhoto: () async {
          captures++;
          if (captures == 1) {
            await raw1.writeAsBytes(_buildSyntheticJpeg(flatBlur: true));
            return raw1.path;
          }
          await raw2.writeAsBytes(_buildSyntheticJpeg());
          // Simulate lifecycle pause / dispose arriving while takePicture was in flight.
          cubit.setCameraReady(false);
          return raw2.path;
        },
      );

      expect(pipeline.ocrPipelineCount, 0);
      expect(await raw1.exists(), isFalse);
      expect(await raw2.exists(), isFalse);
      expect(_croppedJpegsIn(tempDir), isEmpty);
      expect(cubit.state.isCapturing, isFalse);
    });

    test('holds ONE AF/AE lock across all retries and restores auto BEFORE OCR starts', () async {
      final tempDir = await Directory.systemTemp.createTemp('grail_c_lock_');
      addTearDown(() async {
        if (await tempDir.exists()) {
          await tempDir.delete(recursive: true);
        }
      });

      final lockTarget = _FakeCameraLockTarget();
      final pipeline = _CountingPipeline(
        visionEngine: _StubVisionEngine(_rawSuccessOcr),
      )..onOcrStart = () {
          lockTarget.events.add('ocr_start');
        };
      final cubit = ScannerCubit(
        pipeline: pipeline,
        hapticFeedback: () async {},
        tempDirectoryProvider: () async => tempDir,
      );
      addTearDown(cubit.close);
      cubit.setCameraReady(true);
      expect(cubit.beginCapture(status: 'Focusing...'), isTrue);

      var captures = 0;
      final selection = await CameraCaptureSession.runWithFocusAndExposureLock<BestFrameSelection?>(
        target: lockTarget,
        guideCenterPoint: const Offset(0.5, 0.5),
        delay: (_) async {},
        onStatusChanged: cubit.updateCaptureStatus,
        action: (lockResult) => cubit.acquireBestFrame(
          viewportSize: const Size(390, 844),
          delay: (_) async {},
          focusMs: lockResult.focusDurationMs,
          afLockApplied: lockResult.afLockApplied,
          aeLockApplied: lockResult.aeLockApplied,
          capturePhoto: () async {
            final idx = captures++;
            lockTarget.events.add('takePicture_${idx + 1}');
            final file = File('${tempDir.path}/raw_$idx.jpg');
            await file.writeAsBytes(_buildSyntheticJpeg(flatBlur: idx == 0));
            return file.path;
          },
        ),
      );

      expect(selection, isNotNull);
      await cubit.extractBestFrame(selection!);

      expect(
        lockTarget.events,
        [
          'setFocusPoint',
          'setExposurePoint',
          'focus:locked',
          'exposure:locked',
          'takePicture_1',
          'takePicture_2',
          'focus:auto',
          'exposure:auto',
          'ocr_start',
        ],
      );
    });

    test('CaptureMetrics and ScannerDebugMetrics defaults and propagation work cleanly', () {
      const defaults = CaptureMetrics(sharpnessScore: 75.0, glareRatio: 0.05);
      expect(defaults.captureMs, 0);
      expect(defaults.blurRetryCount, 0);
      final defaultJson = defaults.toJson();
      expect(defaultJson['captureMs'], 0);
      expect(defaultJson['blurRetryCount'], 0);

      const debugDefaults = ScannerDebugMetrics();
      expect(debugDefaults.captureMs, 0);
      expect(debugDefaults.blurRetryCount, 0);

      final updated = debugDefaults.copyWith(captureMs: 620, blurRetryCount: 2);
      expect(updated.captureMs, 620);
      expect(updated.blurRetryCount, 2);
    });
  });
}
