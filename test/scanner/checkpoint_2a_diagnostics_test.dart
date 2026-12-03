import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart' show Size;
import 'package:flutter_test/flutter_test.dart';
import 'package:grail_ocr/src/features/scanner/data/vision/frame_preprocessor.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/ocr_text_block.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/scan_mode.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/scanner_debug_metrics.dart';
import 'package:grail_ocr/src/features/scanner/domain/services/card_scan_pipeline.dart';
import 'package:grail_ocr/src/features/scanner/domain/services/on_device_vision_engine.dart';
import 'package:grail_ocr/src/features/scanner/presentation/bloc/scanner_cubit.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

class _StubVisionEngine implements OnDeviceVisionEngine {
  _StubVisionEngine(this.handler);

  final List<OcrTextBlock> Function(int callIndex, VisionImagePayload image)
      handler;
  int ocrCallCount = 0;

  @override
  Future<List<OcrTextBlock>> recognizeText(VisionImagePayload image) async {
    final idx = ocrCallCount++;
    return handler(idx, image);
  }

  @override
  Future<List<String>> detectBarcodes(VisionImagePayload image) async =>
      const [];

  @override
  Future<void> dispose() async {}
}

Uint8List _buildAsymmetricCardJpeg({
  int width = 1080,
  int height = 1920,
}) {
  final bytes = Uint8List(width * height);
  for (var r = 0; r < height; r++) {
    for (var c = 0; c < width; c++) {
      final checker = ((r ~/ 6 + c ~/ 6) % 2 == 0) ? 0 : 25;
      bytes[r * width + c] = c < width ~/ 2 ? (25 + checker) : (210 + checker);
    }
  }
  final gray = cv.Mat.fromList(height, width, cv.MatType.CV_8UC1, bytes);
  final bgr = cv.cvtColor(gray, cv.COLOR_GRAY2BGR);
  try {
    final (ok, encoded) = cv.imencode('.jpg', bgr);
    if (!ok) {
      throw StateError('Failed to encode asymmetric JPEG');
    }
    return encoded;
  } finally {
    bgr.dispose();
    gray.dispose();
  }
}

Uint8List _buildAutoCroppableCardJpeg({
  int width = 1080,
  int height = 1920,
}) {
  final bytes = Uint8List(width * height)..fillRange(0, width * height, 25);
  final cardLeft = (width * 0.22).round();
  final cardRight = (width * 0.80).round();
  final cardTop = (height * 0.22).round();
  final cardBottom = (height * 0.68).round();

  for (var r = cardTop; r < cardBottom; r++) {
    for (var c = cardLeft; c < cardRight; c++) {
      final isBorder = r < cardTop + 12 ||
          r >= cardBottom - 12 ||
          c < cardLeft + 12 ||
          c >= cardRight - 12;
      final texture = ((r ~/ 6 + c ~/ 6) % 2 == 0) ? 180 : 210;
      bytes[r * width + c] = isBorder ? 240 : texture;
    }
  }

  final gray = cv.Mat.fromList(height, width, cv.MatType.CV_8UC1, bytes);
  final bgr = cv.cvtColor(gray, cv.COLOR_GRAY2BGR);
  try {
    final (ok, encoded) = cv.imencode('.jpg', bgr);
    if (!ok) {
      throw StateError('Failed to encode card scene JPEG');
    }
    return encoded;
  } finally {
    bgr.dispose();
    gray.dispose();
  }
}

void main() {
  group('Checkpoint 2A — Auto-Crop, Luminance & Pass Trace Diagnostics', () {
    test('records canny strategy, areaFraction, aspectRatio, and warp angles on auto-cropped card', () async {
      const preprocessor = FramePreprocessor();
      final result = await preprocessor.preprocessCapturedPhoto(
        CapturedPhotoInput(
          jpegBytes: _buildAutoCroppableCardJpeg(),
          previewAspectRatio: 390 / 844,
          normalizedGuide: const NormalizedRect(
            left: 0.11,
            top: 0.17,
            width: 0.78,
            height: 0.50,
          ),
          mode: ScanMode.raw,
        ),
      );

      expect(result.cardAutoCropped, isTrue);
      expect(result.autoCropStrategy, 'canny');
      expect(result.autoCropFallbackReason, 'none');
      expect(result.autoCropAreaFraction, greaterThan(0.35));
      expect(result.autoCropAspectRatio, inInclusiveRange(0.58, 0.82));
      expect(result.warpMinEdgeRatio, greaterThan(0.90));
      expect(result.warpMinCornerAngleDeg, inInclusiveRange(80.0, 95.0));
      expect(result.warpMaxCornerAngleDeg, inInclusiveRange(85.0, 100.0));
      expect(result.debugGeometry?.warpQuadInSearch, hasLength(4));
      expect(result.topCandidateContours, isNotEmpty);
      expect(result.topCandidateContours.first.rank, 1);
      expect(result.topCandidateContours.first.accepted, isTrue);
      expect(result.topCandidateContours.first.reason, 'accepted');
      expect(result.topStripSharpness, isNotNull);
      expect(result.bottomStripSharpness, isNotNull);
      expect(result.prepDecodeMs, isNotNull);
      expect(result.prepCropMs, isNotNull);
      expect(result.prepRoiMs, isNotNull);
    });

    test('records fallback reason, corner luminance decisions, and OCR pass sequence without altering CaptureMetrics JSON', () async {
      final vision = _StubVisionEngine((callIdx, _) {
        if (callIdx == 0) {
          return const [
            OcrTextBlock(
              text: 'Umbreon VMAX',
              left: 0.1,
              top: 0.2,
              width: 0.4,
              height: 0.4,
            ),
          ];
        }
        if (callIdx == 1 || callIdx == 2) {
          return const [
            OcrTextBlock(
              text: 'NOISE',
              left: 0.1,
              top: 0.3,
              width: 0.2,
              height: 0.2,
            ),
          ];
        }
        return const [
          OcrTextBlock(
            text: 'E EVS EN 215/203',
            left: 0.05,
            top: 0.3,
            width: 0.5,
            height: 0.3,
          ),
        ];
      });

      final pipeline = CardScanPipeline(
        preprocessor: const FramePreprocessor(),
        visionEngine: vision,
      );

      final outcome = await pipeline.processCapturedPhoto(
        CapturedPhotoInput(
          jpegBytes: _buildAsymmetricCardJpeg(),
          previewAspectRatio: 390 / 844,
          normalizedGuide: const NormalizedRect(
            left: 0.11,
            top: 0.17,
            width: 0.78,
            height: 0.50,
          ),
          mode: ScanMode.raw,
        ),
      );

      final debug = outcome.debugMetrics;
      expect(debug.cardAutoCropped, isFalse);
      expect(debug.autoCropStrategy, 'fallback');
      expect(debug.autoCropFallbackReason, isNot('none'));
      expect(debug.warpMinEdgeRatio, isNull);
      expect(debug.blMeanLuma, lessThan(kDarkCornerLuminanceThreshold));
      expect(debug.blIsDark, isTrue);
      expect(debug.brMeanLuma, greaterThan(kDarkCornerLuminanceThreshold));
      expect(debug.brIsDark, isFalse);
      expect(debug.roiMeanLuma, isNotNull);
      expect(debug.roiIsDark, isFalse);
      expect(debug.topStripSharpness, greaterThanOrEqualTo(0.0));
      expect(debug.bottomStripSharpness, greaterThanOrEqualTo(0.0));
      expect(debug.topCandidateContours.length, inInclusiveRange(1, 3));
      expect(debug.topCandidateContours.first, contains('#1:'));
      expect(debug.topCandidateContours.first, isNot(contains(',')));

      expect(debug.ocrPassSequence, [
        'topStrip',
        'bottomLeft(inverted)',
        'bottomLeft(hollow_erode)',
        'bottomRight(raw)',
      ]);
      expect(debug.collectorNumberPass, 'bottomRight(raw)');

      // CaptureMetrics exported JSON must not include 2A debug-only fields.
      final exportedMetricsJson = outcome.extractedData.captureMetrics.toJson();
      expect(exportedMetricsJson.containsKey('autoCropStrategy'), isFalse);
      expect(exportedMetricsJson.containsKey('ocrPassSequence'), isFalse);
      expect(exportedMetricsJson.containsKey('blMeanLuma'), isFalse);
    });

    test('Save Debug ROIs writes annotated artifacts, original raw JPEG, and metadata JSON supporting offline replay', () async {
      final tempRoot = await Directory.systemTemp.createTemp('grail_2a_replay_');
      addTearDown(() async {
        if (await tempRoot.exists()) {
          await tempRoot.delete(recursive: true);
        }
      });

      final rawPhotoFile = File('${tempRoot.path}/camera_capture.jpg');
      await rawPhotoFile.writeAsBytes(_buildAsymmetricCardJpeg());

      List<String>? sharedPaths;
      final cubit = ScannerCubit(
        pipeline: CardScanPipeline(
          preprocessor: const FramePreprocessor(),
          visionEngine: _StubVisionEngine((callIdx, _) {
            if (callIdx == 0) {
              return const [
                OcrTextBlock(
                  text: 'Raichu & Alolan Raichu GX',
                  left: 0.1,
                  top: 0.2,
                  width: 0.5,
                  height: 0.4,
                ),
              ];
            }
            return const [
              OcrTextBlock(
                text: '241/236',
                left: 0.1,
                top: 0.3,
                width: 0.4,
                height: 0.3,
              ),
            ];
          }),
        ),
        hapticFeedback: () async {},
        tempDirectoryProvider: () async => tempRoot,
        debugFileSharer: (paths, {subject, text}) async {
          sharedPaths = paths;
        },
      );
      addTearDown(cubit.close);
      cubit.setCameraReady(true);

      await cubit.captureAndExtract(
        photoPath: rawPhotoFile.path,
        viewportSize: const Size(390, 844),
        sensorOrientation: 90,
      );

      // Raw camera photo deleted immediately after extraction.
      expect(await rawPhotoFile.exists(), isFalse);

      final savedDirPath = await cubit.saveDebugRois();
      expect(savedDirPath, isNotNull);
      final savedDir = Directory(savedDirPath!);
      final files = savedDir.listSync().whereType<File>().toList();
      final names = files.map((f) => f.uri.pathSegments.last).toList();

      final croppedRoisName =
          names.singleWhere((n) => n.endsWith('_debug_cropped_rois.png'));
      final frameGuidesName =
          names.singleWhere((n) => n.endsWith('_debug_frame_guides.jpg'));
      final cannyEdgesName =
          names.singleWhere((n) => n.endsWith('_debug_canny_edges.png'));
      final searchContoursName =
          names.singleWhere((n) => n.endsWith('_debug_search_contours.png'));
      final originalRawName =
          names.singleWhere((n) => n.endsWith('_original_raw.jpg'));
      final metaJsonName =
          names.singleWhere((n) => n.endsWith('_capture_meta.json'));

      expect(File('${savedDir.path}/$croppedRoisName').lengthSync(), greaterThan(0));
      expect(File('${savedDir.path}/$frameGuidesName').lengthSync(), greaterThan(0));
      expect(File('${savedDir.path}/$cannyEdgesName').lengthSync(), greaterThan(0));
      expect(
        File('${savedDir.path}/$searchContoursName').lengthSync(),
        greaterThan(0),
      );

      final metaFile = File('${savedDir.path}/$metaJsonName');
      final metaMap =
          jsonDecode(await metaFile.readAsString()) as Map<String, Object?>;
      expect(metaMap['mode'], 'raw');
      expect(metaMap['sensorOrientation'], 90);
      expect(metaMap['searchRect'], isNotNull);
      expect(metaMap['fallbackRect'], isNotNull);
      expect(metaMap['roiRectsInCard'], isNotNull);
      expect(metaMap['roiRectsInFrame'], isNotNull);

      // Share sends PNGs + annotated frame JPG + original raw JPG + meta JSON.
      await cubit.shareDebugRois();
      expect(sharedPaths, isNotNull);
      expect(sharedPaths!.length, names.length);

      // Offline replay from saved raw JPEG + capture_meta.json reproduces preprocessing metrics.
      final replayInput = FramePreprocessor.buildInputFromCaptureMeta(
        rawJpegPath: '${savedDir.path}/$originalRawName',
        meta: metaMap,
      );
      final replayed =
          await const FramePreprocessor().preprocessCapturedPhoto(replayInput);

      expect(
        replayed.sharpnessScore,
        closeTo(cubit.state.debugMetrics.sharpnessScore, 1e-6),
      );
      expect(
        replayed.glareRatio,
        closeTo(cubit.state.debugMetrics.glareRatio, 1e-6),
      );
      expect(
        replayed.autoCropFallbackReason,
        cubit.state.debugMetrics.autoCropFallbackReason,
      );
      expect(
        replayed.blMeanLuma,
        closeTo(cubit.state.debugMetrics.blMeanLuma!, 1e-6),
      );
    });

    test('ScannerDebugMetrics defaults remain backwards-compatible', () {
      const defaults = ScannerDebugMetrics();
      expect(defaults.autoCropStrategy, isNull);
      expect(defaults.autoCropFallbackReason, isNull);
      expect(defaults.ocrPassSequence, isEmpty);
      expect(defaults.collectorNumberPass, isNull);
      expect(defaults.topCandidateContours, isEmpty);
      expect(defaults.topStripSharpness, isNull);
      expect(defaults.bottomStripSharpness, isNull);
    });
  });
}
