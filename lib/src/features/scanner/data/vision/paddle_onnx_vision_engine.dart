import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/services.dart' show AssetBundle, rootBundle;
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

import '../../domain/entities/ocr_text_block.dart';
import '../../domain/entities/scanner_failure.dart';
import '../../domain/services/on_device_vision_engine.dart';
import 'paddle_ctc_decoder.dart';

class PaddlePixelBox {
  const PaddlePixelBox({
    required this.left,
    required this.top,
    required this.width,
    required this.height,
  });

  final int left;
  final int top;
  final int width;
  final int height;

  int get right => left + width;
  int get bottom => top + height;
}

class DetPreprocessResult {
  const DetPreprocessResult({
    required this.tensorData,
    required this.paddedWidth,
    required this.paddedHeight,
    required this.resizedWidth,
    required this.resizedHeight,
    required this.scale,
  });

  final Float32List tensorData;
  final int paddedWidth;
  final int paddedHeight;
  final int resizedWidth;
  final int resizedHeight;
  final double scale;
}

class RecPreprocessResult {
  const RecPreprocessResult({
    required this.tensorData,
    required this.width,
    required this.height,
  });

  final Float32List tensorData;
  final int width;
  final int height;
}

class PaddleOnnxVisionEngine implements OnDeviceVisionEngine {
  PaddleOnnxVisionEngine({
    this._onnxRuntime,
    this._assetBundle,
    this.detAssetPath = defaultDetAssetPath,
    this.recAssetPath = defaultRecAssetPath,
    this.dictAssetPath = defaultDictAssetPath,
  });

  static const String defaultDetAssetPath = 'assets/models/paddle_ocr/det.onnx';
  static const String defaultRecAssetPath = 'assets/models/paddle_ocr/rec.onnx';
  static const String defaultDictAssetPath = 'assets/models/paddle_ocr/dict.txt';

  static const int detMaxSidePx = 480;
  static const int detStrideMultiple = 32;
  static const double detProbThreshold = 0.30;
  static const int detMinBoxWidthPx = 8;
  static const int detMinBoxHeightPx = 6;
  static const double detExpandHorizontalFraction = 0.12;
  static const double detExpandVerticalFraction = 0.22;

  /// Verified from `assets/models/paddle_ocr/rec.onnx` input shape `[N, 3, 48, W]`.
  static const int recInputHeightPx = 48;
  static const int recMaxWidthPx = 480;
  static const int recMinWidthPx = 8;

  /// Verified from `assets/models/paddle_ocr/rec.onnx` output shape `[N, T, 438]`.
  static const int recExpectedClasses = 438;

  static const List<double> _detMean = [0.485, 0.456, 0.406];
  static const List<double> _detStd = [0.229, 0.224, 0.225];

  OnnxRuntime? _onnxRuntime;
  final AssetBundle? _assetBundle;
  final String detAssetPath;
  final String recAssetPath;
  final String dictAssetPath;

  OrtSession? _detSession;
  OrtSession? _recSession;
  PaddleCtcDecoder? _decoder;
  Future<void>? _initFuture;
  bool _disposed = false;

  Future<void> _ensureInitialized() async {
    if (_disposed) {
      throw const ScannerFailure(
        kind: ScannerFailureKind.vision,
        message: 'PaddleOnnxVisionEngine has already been disposed.',
      );
    }
    if (_detSession != null && _recSession != null && _decoder != null) {
      return;
    }
    _initFuture ??= _loadAssetsAndSessions();
    try {
      await _initFuture;
    } catch (error) {
      _initFuture = null;
      rethrow;
    }
  }

  Future<void> _loadAssetsAndSessions() async {
    final runtime = _onnxRuntime ??= OnnxRuntime();
    final bundle = _assetBundle ?? rootBundle;
    final options = OrtSessionOptions(
      intraOpNumThreads: 2,
      interOpNumThreads: 1,
    );

    final dictFuture = bundle.loadString(dictAssetPath);
    final detFuture = runtime.createSessionFromAsset(detAssetPath, options: options);
    final recFuture = runtime.createSessionFromAsset(recAssetPath, options: options);

    final dictContent = await dictFuture;
    final detSession = await detFuture;
    final recSession = await recFuture;

    if (_disposed) {
      await detSession.close();
      await recSession.close();
      return;
    }

    _decoder = PaddleCtcDecoder.fromDictContent(
      dictContent,
      expectedClassCount: recExpectedClasses,
    );
    _detSession = detSession;
    _recSession = recSession;
  }

  @override
  Future<List<OcrTextBlock>> recognizeText(VisionImagePayload image) async {
    try {
      await _ensureInitialized();
      final detSession = _detSession!;
      final recSession = _recSession!;
      final decoder = _decoder!;

      final rgbMat = _payloadToRgbMat(image);
      try {
        if (rgbMat.isEmpty || rgbMat.cols < 2 || rgbMat.rows < 2) {
          return const [];
        }

        final boxes = await _detectTextBoxes(detSession, rgbMat);
        final candidateBoxes = boxes.isNotEmpty
            ? boxes
            : <PaddlePixelBox>[
                PaddlePixelBox(
                  left: 0,
                  top: 0,
                  width: rgbMat.cols,
                  height: rgbMat.rows,
                ),
              ];

        final results = <OcrTextBlock>[];
        for (final box in candidateBoxes) {
          final cropRect = cv.Rect(
            box.left.clamp(0, rgbMat.cols - 1),
            box.top.clamp(0, rgbMat.rows - 1),
            box.width.clamp(1, rgbMat.cols - box.left.clamp(0, rgbMat.cols - 1)),
            box.height.clamp(1, rgbMat.rows - box.top.clamp(0, rgbMat.rows - 1)),
          );
          if (cropRect.width < 2 || cropRect.height < 2) {
            continue;
          }

          final crop = rgbMat.region(cropRect);
          try {
            final decoded = await _recognizeCrop(recSession, decoder, crop);
            if (decoded == null || decoded.text.isEmpty) {
              continue;
            }
            results.add(
              OcrCoordinateNormalizer.fromPixelBox(
                text: decoded.text,
                pixelLeft: cropRect.x.toDouble(),
                pixelTop: cropRect.y.toDouble(),
                pixelWidth: cropRect.width.toDouble(),
                pixelHeight: cropRect.height.toDouble(),
                imageWidth: rgbMat.cols,
                imageHeight: rgbMat.rows,
                confidence: decoded.confidence,
              ),
            );
          } finally {
            crop.dispose();
          }
        }
        return results;
      } finally {
        rgbMat.dispose();
      }
    } catch (error) {
      if (error is ScannerFailure) {
        rethrow;
      }
      throw ScannerFailure(
        kind: ScannerFailureKind.vision,
        message: 'PaddleOCR ONNX inference failed: $error',
        cause: error,
      );
    }
  }

  Future<List<PaddlePixelBox>> _detectTextBoxes(
    OrtSession detSession,
    cv.Mat rgbMat,
  ) async {
    final prep = prepareDetInput(rgbMat);
    final inputName =
        detSession.inputNames.isNotEmpty ? detSession.inputNames.first : 'x';
    final outputName = detSession.outputNames.isNotEmpty
        ? detSession.outputNames.first
        : 'fetch_name_0';

    OrtValue? inputTensor;
    Map<String, OrtValue>? outputs;
    try {
      inputTensor = await OrtValue.fromList(
        prep.tensorData,
        [1, 3, prep.paddedHeight, prep.paddedWidth],
      );
      outputs = await detSession.run({inputName: inputTensor});
      final outTensor = outputs[outputName] ?? outputs.values.first;
      final probFlat = await outTensor.asFlattenedList();

      return extractDetBoxesFromProbMap(
        probMap: probFlat,
        mapWidth: prep.paddedWidth,
        mapHeight: prep.paddedHeight,
        activeWidth: prep.resizedWidth,
        activeHeight: prep.resizedHeight,
        scale: prep.scale,
        roiWidth: rgbMat.cols,
        roiHeight: rgbMat.rows,
      );
    } finally {
      if (outputs != null) {
        for (final val in outputs.values) {
          await val.dispose();
        }
      }
      await inputTensor?.dispose();
    }
  }

  Future<DecodedCtcResult?> _recognizeCrop(
    OrtSession recSession,
    PaddleCtcDecoder decoder,
    cv.Mat rgbCrop,
  ) async {
    final prep = prepareRecInput(rgbCrop);
    final inputName =
        recSession.inputNames.isNotEmpty ? recSession.inputNames.first : 'x';
    final outputName = recSession.outputNames.isNotEmpty
        ? recSession.outputNames.first
        : 'fetch_name_0';

    OrtValue? inputTensor;
    Map<String, OrtValue>? outputs;
    try {
      inputTensor = await OrtValue.fromList(
        prep.tensorData,
        [1, 3, prep.height, prep.width],
      );
      outputs = await recSession.run({inputName: inputTensor});
      final outTensor = outputs[outputName] ?? outputs.values.first;
      final shape = outTensor.shape;
      final logitsFlat = await outTensor.asFlattenedList();

      if (shape.length < 3 || logitsFlat.isEmpty) {
        return null;
      }
      final timeSteps = shape[shape.length - 2];
      final numClasses = shape[shape.length - 1];
      if (timeSteps <= 0 || numClasses <= 0) {
        return null;
      }

      final scores = List<double>.generate(
        logitsFlat.length,
        (i) => (logitsFlat[i] as num).toDouble(),
        growable: false,
      );
      return decoder.decode(
        scores,
        timeSteps: timeSteps,
        numClasses: numClasses,
      );
    } finally {
      if (outputs != null) {
        for (final val in outputs.values) {
          await val.dispose();
        }
      }
      await inputTensor?.dispose();
    }
  }

  static DetPreprocessResult prepareDetInput(cv.Mat rgbMat) {
    final srcW = rgbMat.cols;
    final srcH = rgbMat.rows;
    final maxSide = math.max(srcW, srcH);
    final scale = maxSide > detMaxSidePx ? detMaxSidePx / maxSide : 1.0;
    final resizedW = math.max(1, (srcW * scale).round());
    final resizedH = math.max(1, (srcH * scale).round());
    final paddedW =
        math.max(detStrideMultiple, ((resizedW + detStrideMultiple - 1) ~/ detStrideMultiple) * detStrideMultiple);
    final paddedH =
        math.max(detStrideMultiple, ((resizedH + detStrideMultiple - 1) ~/ detStrideMultiple) * detStrideMultiple);

    cv.Mat? resized;
    cv.Mat? padded;
    cv.Mat? contiguous;
    try {
      resized = (resizedW != srcW || resizedH != srcH)
          ? cv.resize(
              rgbMat,
              (resizedW, resizedH),
              interpolation: cv.INTER_LINEAR,
            )
          : rgbMat;

      final padBottom = paddedH - resizedH;
      final padRight = paddedW - resizedW;
      padded = (padBottom > 0 || padRight > 0)
          ? cv.copyMakeBorder(
              resized,
              0,
              padBottom,
              0,
              padRight,
              cv.BORDER_CONSTANT,
              value: cv.Scalar(0, 0, 0, 0),
            )
          : resized;

      contiguous = padded.isContinuous ? padded : padded.clone();
      final bytes = contiguous.data;
      final planeSize = paddedW * paddedH;
      final tensor = Float32List(3 * planeSize);

      for (var i = 0; i < planeSize; i++) {
        final pxOffset = i * 3;
        final r = bytes[pxOffset] / 255.0;
        final g = bytes[pxOffset + 1] / 255.0;
        final b = bytes[pxOffset + 2] / 255.0;
        tensor[i] = (r - _detMean[0]) / _detStd[0];
        tensor[planeSize + i] = (g - _detMean[1]) / _detStd[1];
        tensor[2 * planeSize + i] = (b - _detMean[2]) / _detStd[2];
      }

      return DetPreprocessResult(
        tensorData: tensor,
        paddedWidth: paddedW,
        paddedHeight: paddedH,
        resizedWidth: resizedW,
        resizedHeight: resizedH,
        scale: scale,
      );
    } finally {
      if (contiguous != null && !identical(contiguous, padded)) {
        contiguous.dispose();
      }
      if (padded != null && !identical(padded, resized)) {
        padded.dispose();
      }
      if (resized != null && !identical(resized, rgbMat)) {
        resized.dispose();
      }
    }
  }

  static List<PaddlePixelBox> extractDetBoxesFromProbMap({
    required List<dynamic> probMap,
    required int mapWidth,
    required int mapHeight,
    required int activeWidth,
    required int activeHeight,
    required double scale,
    required int roiWidth,
    required int roiHeight,
  }) {
    final total = mapWidth * mapHeight;
    if (probMap.length < total || mapWidth <= 0 || mapHeight <= 0) {
      return const [];
    }

    final u8 = Uint8List(total);
    for (var i = 0; i < total; i++) {
      final p = (probMap[i] as num).toDouble();
      u8[i] = (p * 255.0).round().clamp(0, 255);
    }

    cv.Mat? probMat;
    cv.Mat? binMat;
    cv.Contours? contours;
    cv.VecVec4i? hierarchy;

    try {
      probMat = cv.Mat.fromList(mapHeight, mapWidth, cv.MatType.CV_8UC1, u8);
      // 0.30 * 255 = 76.5 -> threshold > 76 captures probabilities >= 0.30.
      final (_, thresholded) = cv.threshold(
        probMat,
        (detProbThreshold * 255.0).floorToDouble(),
        255.0,
        cv.THRESH_BINARY,
      );
      binMat = thresholded;

      final (foundContours, foundHierarchy) = cv.findContours(
        binMat,
        cv.RETR_EXTERNAL,
        cv.CHAIN_APPROX_SIMPLE,
      );
      contours = foundContours;
      hierarchy = foundHierarchy;

      final boxes = <PaddlePixelBox>[];
      for (var i = 0; i < contours.length; i++) {
        final detRect = cv.boundingRect(contours[i]);
        final clampedLeft = detRect.x.clamp(0, activeWidth);
        final clampedTop = detRect.y.clamp(0, activeHeight);
        final clampedRight = (detRect.x + detRect.width).clamp(0, activeWidth);
        final clampedBottom = (detRect.y + detRect.height).clamp(0, activeHeight);

        final detW = clampedRight - clampedLeft;
        final detH = clampedBottom - clampedTop;
        if (detW < detMinBoxWidthPx || detH < detMinBoxHeightPx) {
          continue;
        }

        final rawW = detW / scale;
        final rawH = detH / scale;
        if (rawW < detMinBoxWidthPx || rawH < detMinBoxHeightPx) {
          continue;
        }

        final rawLeft = clampedLeft / scale;
        final rawTop = clampedTop / scale;
        final padX = rawW * (detExpandHorizontalFraction / 2.0);
        final padY = rawH * (detExpandVerticalFraction / 2.0);

        final left = (rawLeft - padX).floor().clamp(0, roiWidth - 1);
        final top = (rawTop - padY).floor().clamp(0, roiHeight - 1);
        final right = (rawLeft + rawW + padX).ceil().clamp(left + 1, roiWidth);
        final bottom = (rawTop + rawH + padY).ceil().clamp(top + 1, roiHeight);

        boxes.add(
          PaddlePixelBox(
            left: left,
            top: top,
            width: right - left,
            height: bottom - top,
          ),
        );
      }

      boxes.sort((a, b) {
        final topCmp = a.top.compareTo(b.top);
        return topCmp != 0 ? topCmp : a.left.compareTo(b.left);
      });
      return boxes;
    } finally {
      hierarchy?.dispose();
      contours?.dispose();
      binMat?.dispose();
      probMat?.dispose();
    }
  }

  static RecPreprocessResult prepareRecInput(cv.Mat rgbCrop) {
    final targetW = ((rgbCrop.cols * recInputHeightPx) / math.max(1, rgbCrop.rows))
        .round()
        .clamp(recMinWidthPx, recMaxWidthPx);

    cv.Mat? resized;
    cv.Mat? contiguous;
    try {
      resized = (rgbCrop.cols != targetW || rgbCrop.rows != recInputHeightPx)
          ? cv.resize(
              rgbCrop,
              (targetW, recInputHeightPx),
              interpolation: cv.INTER_LINEAR,
            )
          : rgbCrop;
      contiguous = resized.isContinuous ? resized : resized.clone();
      final bytes = contiguous.data;
      final planeSize = targetW * recInputHeightPx;
      final tensor = Float32List(3 * planeSize);

      for (var i = 0; i < planeSize; i++) {
        final pxOffset = i * 3;
        tensor[i] = (bytes[pxOffset] / 255.0 - 0.5) / 0.5;
        tensor[planeSize + i] = (bytes[pxOffset + 1] / 255.0 - 0.5) / 0.5;
        tensor[2 * planeSize + i] = (bytes[pxOffset + 2] / 255.0 - 0.5) / 0.5;
      }

      return RecPreprocessResult(
        tensorData: tensor,
        width: targetW,
        height: recInputHeightPx,
      );
    } finally {
      if (contiguous != null && !identical(contiguous, resized)) {
        contiguous.dispose();
      }
      if (resized != null && !identical(resized, rgbCrop)) {
        resized.dispose();
      }
    }
  }

  static cv.Mat _payloadToRgbMat(VisionImagePayload image) {
    final encodedPng = image.encodedPngBytes;
    if (encodedPng != null && encodedPng.isNotEmpty) {
      final bgr = cv.imdecode(encodedPng, cv.IMREAD_COLOR);
      try {
        return cv.cvtColor(bgr, cv.COLOR_BGR2RGB);
      } finally {
        bgr.dispose();
      }
    }

    final rgba = image.rgbaBytes;
    if (rgba != null && rgba.length >= image.width * image.height * 4) {
      final rgbaMat = cv.Mat.fromList(
        image.height,
        image.width,
        cv.MatType.CV_8UC4,
        Uint8List.sublistView(rgba, 0, image.width * image.height * 4),
      );
      try {
        return cv.cvtColor(rgbaMat, cv.COLOR_RGBA2RGB);
      } finally {
        rgbaMat.dispose();
      }
    }

    final grayBytes = image.grayBytes ??
        ((image.nv21Bytes != null &&
                image.nv21Bytes!.length >= image.width * image.height)
            ? Uint8List.sublistView(
                image.nv21Bytes!,
                0,
                image.width * image.height,
              )
            : null);
    if (grayBytes != null && grayBytes.isNotEmpty) {
      final grayMat = cv.Mat.fromList(
        image.height,
        image.width,
        cv.MatType.CV_8UC1,
        grayBytes,
      );
      try {
        return cv.cvtColor(grayMat, cv.COLOR_GRAY2RGB);
      } finally {
        grayMat.dispose();
      }
    }

    throw const ScannerFailure(
      kind: ScannerFailureKind.vision,
      message: 'PaddleOnnxVisionEngine requires gray, NV21, RGBA, or PNG bytes.',
    );
  }

  @override
  Future<List<String>> detectBarcodes(VisionImagePayload image) async => const [];

  @override
  Future<void> dispose() async {
    _disposed = true;
    final pendingInit = _initFuture;
    if (pendingInit != null) {
      try {
        await pendingInit;
      } catch (_) {
        // Ignore initialization errors during teardown.
      }
    }
    final det = _detSession;
    final rec = _recSession;
    _detSession = null;
    _recSession = null;
    _decoder = null;
    await Future.wait([
      if (det != null) det.close(),
      if (rec != null) rec.close(),
    ]);
  }
}
