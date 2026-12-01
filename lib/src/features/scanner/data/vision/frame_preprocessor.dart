import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:opencv_dart/opencv_dart.dart' as cv;

import '../../domain/entities/scan_mode.dart';
import '../../domain/entities/scanner_failure.dart';
import '../../domain/services/on_device_vision_engine.dart';

const double kDefaultSharpnessThreshold = 40.0;
const double kDefaultGlareThreshold = 0.30;
const double kGlarePixelLuminanceThreshold = 252.0;
const double kDarkRoiMeanLuminanceThreshold = 90.0;
const double kCardCropPaddingNormalized = 0.04;
const int kCroppedCardMaxEdgePx = 1024;
const int kCroppedCardJpegQuality = 88;

enum RawImageFormat {
  bgra8888,
  nv21,
  yuv420,
  jpeg,
}

class NormalizedRect {
  const NormalizedRect({
    required this.left,
    required this.top,
    required this.width,
    required this.height,
  });

  final double left;
  final double top;
  final double width;
  final double height;
}

class TriPassPayload {
  const TriPassPayload({
    required this.rawGray,
    required this.clahe,
    required this.meanLuminance,
    this.inverted,
  });

  final VisionImagePayload rawGray;
  final VisionImagePayload clahe;
  final double meanLuminance;
  final VisionImagePayload? inverted;
}

class CroppedCardSnapshot {
  const CroppedCardSnapshot({
    required this.bgrBytes,
    required this.width,
    required this.height,
  });

  final Uint8List bgrBytes;
  final int width;
  final int height;
}

class RawFrameInput {
  const RawFrameInput({
    required this.planes,
    required this.bytesPerRow,
    required this.bytesPerPixel,
    required this.width,
    required this.height,
    required this.format,
    required this.sensorOrientation,
    required this.previewAspectRatio,
    required this.normalizedGuide,
    required this.mode,
    required this.encodePngForVision,
    this.sharpnessThreshold = kDefaultSharpnessThreshold,
    this.glareThreshold = kDefaultGlareThreshold,
  });

  final List<Uint8List> planes;
  final List<int> bytesPerRow;
  final List<int?> bytesPerPixel;
  final int width;
  final int height;
  final RawImageFormat format;
  final int sensorOrientation;
  final double previewAspectRatio;
  final NormalizedRect normalizedGuide;
  final ScanMode mode;
  final bool encodePngForVision;
  final double sharpnessThreshold;
  final double glareThreshold;
}

class PreprocessedFrameResult {
  const PreprocessedFrameResult({
    required this.sharpnessScore,
    required this.glareRatio,
    required this.isBlurry,
    required this.isGlared,
    this.croppedCard,
    this.topStrip,
    this.bottomStripTriPass,
    this.slabBarcodePayload,
    this.slabLabelTriPass,
  });

  final double sharpnessScore;
  final double glareRatio;
  final bool isBlurry;
  final bool isGlared;
  final CroppedCardSnapshot? croppedCard;
  final VisionImagePayload? topStrip;
  final TriPassPayload? bottomStripTriPass;
  final VisionImagePayload? slabBarcodePayload;
  final TriPassPayload? slabLabelTriPass;
}

class FramePreprocessor {
  const FramePreprocessor();

  Future<PreprocessedFrameResult> process(RawFrameInput input) async {
    try {
      return await Isolate.run(() => _processInIsolate(input));
    } catch (error) {
      if (error is ScannerFailure) {
        rethrow;
      }
      throw ScannerFailure(
        kind: ScannerFailureKind.preprocessing,
        message: 'OpenCV frame preprocessing failed: $error',
        cause: error,
      );
    }
  }

  /// Encodes the sharpest retained raw BGR card crop into a <= 1024px JPEG
  /// (quality 88) once when consensus locks.
  static Future<Uint8List> encodeCroppedCardJpeg(
    CroppedCardSnapshot snapshot,
  ) async {
    try {
      return await Isolate.run(() {
        final mat = cv.Mat.fromList(
          snapshot.height,
          snapshot.width,
          cv.MatType.CV_8UC3,
          snapshot.bgrBytes,
        );
        try {
          return _encodeCroppedCardJpegFromMat(mat);
        } finally {
          mat.dispose();
        }
      });
    } catch (error) {
      if (error is ScannerFailure) {
        rethrow;
      }
      throw ScannerFailure(
        kind: ScannerFailureKind.preprocessing,
        message: 'Failed to encode cropped card JPEG: $error',
        cause: error,
      );
    }
  }

  /// Encodes a raw BGR card crop to PNG on demand (when "Save Debug ROIs" is tapped).
  static Future<Uint8List> encodeCroppedCardPng(
    CroppedCardSnapshot snapshot,
  ) async {
    try {
      return await Isolate.run(() {
        final mat = cv.Mat.fromList(
          snapshot.height,
          snapshot.width,
          cv.MatType.CV_8UC3,
          snapshot.bgrBytes,
        );
        try {
          return _encodePng(mat);
        } finally {
          mat.dispose();
        }
      });
    } catch (error) {
      if (error is ScannerFailure) {
        rethrow;
      }
      throw ScannerFailure(
        kind: ScannerFailureKind.preprocessing,
        message: 'Failed to encode debug card PNG: $error',
        cause: error,
      );
    }
  }

  /// Maps the on-screen viewfinder guide rectangle (rendered inside a
  /// `FittedBox(fit: BoxFit.cover)` viewport) into padded pixel coordinates in
  /// the upright rotated camera frame, adding `+4%` normalized padding on each
  /// side clamped to `[0.0, 1.0]`.
  static cv.Rect computePreviewToFrameCropRect({
    required int frameWidth,
    required int frameHeight,
    required double previewAspectRatio,
    required NormalizedRect guide,
    double paddingNormalized = kCardCropPaddingNormalized,
  }) {
    final frameAspect = frameWidth / frameHeight;
    late double visibleW;
    late double visibleH;
    late double offsetX;
    late double offsetY;

    if (frameAspect > previewAspectRatio) {
      // Camera frame is wider than viewport: BoxFit.cover crops left/right evenly.
      visibleH = frameHeight.toDouble();
      visibleW = visibleH * previewAspectRatio;
      offsetX = (frameWidth - visibleW) / 2.0;
      offsetY = 0.0;
    } else {
      // Camera frame is taller than viewport: BoxFit.cover crops top/bottom evenly.
      visibleW = frameWidth.toDouble();
      visibleH = visibleW / previewAspectRatio;
      offsetX = 0.0;
      offsetY = (frameHeight - visibleH) / 2.0;
    }

    final normLeft = (offsetX + guide.left * visibleW) / frameWidth;
    final normTop = (offsetY + guide.top * visibleH) / frameHeight;
    final normRight =
        (offsetX + (guide.left + guide.width) * visibleW) / frameWidth;
    final normBottom =
        (offsetY + (guide.top + guide.height) * visibleH) / frameHeight;

    final paddedLeft = (normLeft - paddingNormalized).clamp(0.0, 1.0);
    final paddedTop = (normTop - paddingNormalized).clamp(0.0, 1.0);
    final paddedRight = (normRight + paddingNormalized).clamp(0.0, 1.0);
    final paddedBottom = (normBottom + paddingNormalized).clamp(0.0, 1.0);

    final x = (paddedLeft * frameWidth).round().clamp(0, frameWidth - 2);
    final y = (paddedTop * frameHeight).round().clamp(0, frameHeight - 2);
    final right =
        (paddedRight * frameWidth).round().clamp(x + 2, frameWidth);
    final bottom =
        (paddedBottom * frameHeight).round().clamp(y + 2, frameHeight);
    return cv.Rect(x, y, right - x, bottom - y);
  }
}

PreprocessedFrameResult _processInIsolate(RawFrameInput input) {
  final rawBgr = _decodeToBgr(input);
  cv.Mat? rotated;
  cv.Mat? cardMat;
  cv.Mat? grayCard;
  cv.Mat? lap;

  try {
    rotated = _rotateToUpright(rawBgr, input.sensorOrientation);
    final guideRect = FramePreprocessor.computePreviewToFrameCropRect(
      frameWidth: rotated.cols,
      frameHeight: rotated.rows,
      previewAspectRatio: input.previewAspectRatio,
      guide: input.normalizedGuide,
    );
    cardMat = rotated.region(guideRect);

    grayCard = cv.cvtColor(cardMat, cv.COLOR_BGR2GRAY);
    lap = cv.laplacian(grayCard, cv.MatType.CV_64F);
    final (_, stddev) = cv.meanStdDev(lap);
    final sharpnessScore = stddev.val1 * stddev.val1;

    if (sharpnessScore < input.sharpnessThreshold) {
      return PreprocessedFrameResult(
        sharpnessScore: sharpnessScore,
        glareRatio: 0.0,
        isBlurry: true,
        isGlared: false,
      );
    }

    // Glare Gate on the active text ROI:
    // - Raw mode: full-width bottomStrip (y: 0.82–1.00, x: 0.00–1.00)
    // - Graded mode: padded slabLabel (y: 0.00–0.28, x: 0.02–0.98)
    final activeRoiRect = input.mode == ScanMode.graded
        ? _percentRect(cardMat, 0.02, 0.00, 0.98, 0.28)
        : _percentRect(cardMat, 0.00, 0.82, 1.00, 1.00);
    final glareRatio = _computeGlareRatio(grayCard, activeRoiRect);

    if (glareRatio > input.glareThreshold) {
      return PreprocessedFrameResult(
        sharpnessScore: sharpnessScore,
        glareRatio: glareRatio,
        isBlurry: false,
        isGlared: true,
      );
    }

    final croppedCard = _captureCardSnapshot(cardMat);

    if (input.mode == ScanMode.graded) {
      final slabCrop = cardMat.region(activeRoiRect);
      try {
        final slabBarcodePayload = _matToPayload(
          slabCrop,
          isGray: false,
          encodePng: input.encodePngForVision,
          minDimension: 32,
        );
        final slabTriPass = _buildTriPassPayload(
          slabCrop,
          encodePng: input.encodePngForVision,
        );
        return PreprocessedFrameResult(
          sharpnessScore: sharpnessScore,
          glareRatio: glareRatio,
          isBlurry: false,
          isGlared: false,
          croppedCard: croppedCard,
          slabBarcodePayload: slabBarcodePayload,
          slabLabelTriPass: slabTriPass,
        );
      } finally {
        slabCrop.dispose();
      }
    }

    // Raw mode widened & unified ROIs
    final topRect = _percentRect(cardMat, 0.02, 0.00, 0.98, 0.20);
    final bottomRect = activeRoiRect;

    final topMat = cardMat.region(topRect);
    final bottomMat = cardMat.region(bottomRect);

    try {
      final topPayload = _matToPayload(
        topMat,
        isGray: false,
        encodePng: input.encodePngForVision,
        minDimension: 32,
      );
      final bottomTriPass = _buildTriPassPayload(
        bottomMat,
        encodePng: input.encodePngForVision,
      );

      return PreprocessedFrameResult(
        sharpnessScore: sharpnessScore,
        glareRatio: glareRatio,
        isBlurry: false,
        isGlared: false,
        croppedCard: croppedCard,
        topStrip: topPayload,
        bottomStripTriPass: bottomTriPass,
      );
    } finally {
      topMat.dispose();
      bottomMat.dispose();
    }
  } finally {
    lap?.dispose();
    grayCard?.dispose();
    cardMat?.dispose();
    if (rotated != null && !identical(rotated, rawBgr)) {
      rotated.dispose();
    }
    rawBgr.dispose();
  }
}

CroppedCardSnapshot _captureCardSnapshot(cv.Mat cardMat) {
  final maxDim = math.max(cardMat.cols, cardMat.rows);
  cv.Mat? resized;
  cv.Mat? continuousClone;
  try {
    final targetMat = maxDim > kCroppedCardMaxEdgePx
        ? (resized = cv.resize(
            cardMat,
            (
              (cardMat.cols * kCroppedCardMaxEdgePx / maxDim).round(),
              (cardMat.rows * kCroppedCardMaxEdgePx / maxDim).round(),
            ),
            interpolation: cv.INTER_AREA,
          ))
        : (cardMat.isContinuous ? cardMat : (continuousClone = cardMat.clone()));

    return CroppedCardSnapshot(
      bgrBytes: Uint8List.fromList(targetMat.data),
      width: targetMat.cols,
      height: targetMat.rows,
    );
  } finally {
    continuousClone?.dispose();
    resized?.dispose();
  }
}

double _computeGlareRatio(cv.Mat grayCard, cv.Rect roiRect) {
  final roiGray = grayCard.region(roiRect);
  cv.Mat? glareMask;
  try {
    final (_, mask) = cv.threshold(
      roiGray,
      kGlarePixelLuminanceThreshold,
      255,
      cv.THRESH_BINARY,
    );
    glareMask = mask;
    final totalPixels = roiGray.rows * roiGray.cols;
    if (totalPixels <= 0) {
      return 0.0;
    }
    final brightPixels = cv.countNonZero(glareMask);
    return brightPixels / totalPixels;
  } finally {
    glareMask?.dispose();
    roiGray.dispose();
  }
}

TriPassPayload _buildTriPassPayload(
  cv.Mat crop, {
  required bool encodePng,
}) {
  cv.Mat? raw2x;
  cv.Mat? gray2x;
  cv.CLAHE? clahe;
  cv.Mat? claheMat;
  cv.Mat? blurred;
  cv.Mat? enhanced;
  cv.Mat? inverted;

  try {
    raw2x = cv.resize(
      crop,
      (0, 0),
      fx: 2.0,
      fy: 2.0,
      interpolation: cv.INTER_CUBIC,
    );
    gray2x = cv.cvtColor(raw2x, cv.COLOR_BGR2GRAY);
    final rawGrayPayload = _matToPayload(
      gray2x,
      isGray: true,
      encodePng: encodePng,
    );

    clahe = cv.CLAHE.create(2.0, (8, 8));
    claheMat = clahe.apply(gray2x);
    blurred = cv.gaussianBlur(claheMat, (0, 0), 1.2);
    enhanced = cv.addWeighted(claheMat, 1.5, blurred, -0.5, 0.0);
    final clahePayload = _matToPayload(
      enhanced,
      isGray: true,
      encodePng: encodePng,
    );

    final meanLuminance = cv.mean(gray2x).val1;
    VisionImagePayload? invertedPayload;
    if (meanLuminance < kDarkRoiMeanLuminanceThreshold) {
      inverted = cv.bitwiseNOT(gray2x);
      invertedPayload = _matToPayload(
        inverted,
        isGray: true,
        encodePng: encodePng,
      );
    }

    return TriPassPayload(
      rawGray: rawGrayPayload,
      clahe: clahePayload,
      meanLuminance: meanLuminance,
      inverted: invertedPayload,
    );
  } finally {
    inverted?.dispose();
    enhanced?.dispose();
    blurred?.dispose();
    claheMat?.dispose();
    clahe?.dispose();
    gray2x?.dispose();
    raw2x?.dispose();
  }
}

Uint8List _encodeCroppedCardJpegFromMat(cv.Mat cardMat) {
  final maxDim = math.max(cardMat.cols, cardMat.rows);
  cv.Mat? resized;
  final params = cv.VecI32.fromList([
    cv.IMWRITE_JPEG_QUALITY,
    kCroppedCardJpegQuality,
  ]);
  try {
    final targetMat = maxDim > kCroppedCardMaxEdgePx
        ? (resized = cv.resize(
            cardMat,
            (
              (cardMat.cols * kCroppedCardMaxEdgePx / maxDim).round(),
              (cardMat.rows * kCroppedCardMaxEdgePx / maxDim).round(),
            ),
            interpolation: cv.INTER_AREA,
          ))
        : cardMat;

    final (ok, encoded) = cv.imencode('.jpg', targetMat, params: params);
    if (!ok) {
      throw const ScannerFailure(
        kind: ScannerFailureKind.preprocessing,
        message: 'Failed to JPEG-encode cropped card image.',
      );
    }
    return encoded;
  } finally {
    params.dispose();
    resized?.dispose();
  }
}

Uint8List _encodePng(cv.Mat mat) {
  final (ok, encoded) = cv.imencode('.png', mat);
  if (!ok) {
    throw const ScannerFailure(
      kind: ScannerFailureKind.preprocessing,
      message: 'Failed to PNG-encode ROI crop.',
    );
  }
  return encoded;
}

VisionImagePayload _matToPayload(
  cv.Mat mat, {
  required bool isGray,
  required bool encodePng,
  int minDimension = 32,
}) {
  cv.Mat? upscaled;
  final targetMat = (minDimension > 0 &&
          (mat.cols < minDimension || mat.rows < minDimension))
      ? (upscaled = cv.resize(
          mat,
          (
            math.max(mat.cols, minDimension),
            math.max(mat.rows, minDimension),
          ),
          interpolation: cv.INTER_CUBIC,
        ))
      : mat;

  Uint8List? rgbaBytes;
  Uint8List? pngBytes;

  try {
    if (!encodePng) {
      final rgbaMat = cv.cvtColor(
        targetMat,
        isGray ? cv.COLOR_GRAY2RGBA : cv.COLOR_BGR2RGBA,
      );
      try {
        rgbaBytes = Uint8List.fromList(rgbaMat.data);
      } finally {
        rgbaMat.dispose();
      }
    } else {
      pngBytes = _encodePng(targetMat);
    }

    return VisionImagePayload(
      width: targetMat.cols,
      height: targetMat.rows,
      rgbaBytes: rgbaBytes,
      encodedPngBytes: pngBytes,
    );
  } finally {
    upscaled?.dispose();
  }
}

cv.Mat _decodeToBgr(RawFrameInput input) {
  switch (input.format) {
    case RawImageFormat.jpeg:
      final mat = cv.imdecode(input.planes.first, cv.IMREAD_COLOR);
      if (mat.isEmpty) {
        mat.dispose();
        throw const ScannerFailure(
          kind: ScannerFailureKind.preprocessing,
          message: 'Decoded JPEG camera frame was empty.',
        );
      }
      return mat;

    case RawImageFormat.bgra8888:
      final tight = _stripRowPadding(
        input.planes.first,
        rows: input.height,
        rowBytes: input.width * 4,
        stride: input.bytesPerRow.first,
      );
      final bgra = cv.Mat.fromList(
        input.height,
        input.width,
        cv.MatType.CV_8UC4,
        tight,
      );
      try {
        return cv.cvtColor(bgra, cv.COLOR_BGRA2BGR);
      } finally {
        bgra.dispose();
      }

    case RawImageFormat.nv21:
    case RawImageFormat.yuv420:
      final nv21 = _packToTightNv21(input);
      final yuv = cv.Mat.fromList(
        (input.height * 3) ~/ 2,
        input.width,
        cv.MatType.CV_8UC1,
        nv21,
      );
      try {
        return cv.cvtColor(yuv, cv.COLOR_YUV2BGR_NV21);
      } finally {
        yuv.dispose();
      }
  }
}

Uint8List _stripRowPadding(
  Uint8List src, {
  required int rows,
  required int rowBytes,
  required int stride,
}) {
  if (stride == rowBytes && src.length >= rows * rowBytes) {
    return src;
  }
  final out = Uint8List(rows * rowBytes);
  for (var r = 0; r < rows; r++) {
    final srcOffset = r * stride;
    final dstOffset = r * rowBytes;
    out.setRange(dstOffset, dstOffset + rowBytes, src, srcOffset);
  }
  return out;
}

Uint8List _packToTightNv21(RawFrameInput input) {
  final width = input.width;
  final height = input.height;
  final ySize = width * height;
  final uvHeight = height ~/ 2;
  final uvWidth = width ~/ 2;
  final out = Uint8List(ySize + uvWidth * uvHeight * 2);

  final yPlane = input.planes[0];
  final yStride = input.bytesPerRow[0];
  if (yStride == width && yPlane.length >= ySize) {
    out.setRange(0, ySize, yPlane, 0);
  } else {
    for (var r = 0; r < height; r++) {
      out.setRange(r * width, (r + 1) * width, yPlane, r * yStride);
    }
  }

  if (input.planes.length == 1) {
    final uvOffset = yStride * height;
    final uvBytes = uvWidth * uvHeight * 2;
    out.setRange(ySize, ySize + uvBytes, yPlane, uvOffset);
    return out;
  }

  if (input.planes.length == 2) {
    final uvPlane = input.planes[1];
    final uvStride = input.bytesPerRow[1];
    final rowBytes = uvWidth * 2;
    for (var r = 0; r < uvHeight; r++) {
      out.setRange(
        ySize + r * rowBytes,
        ySize + (r + 1) * rowBytes,
        uvPlane,
        r * uvStride,
      );
    }
    return out;
  }

  final uPlane = input.planes[1];
  final vPlane = input.planes[2];
  final uStride = input.bytesPerRow[1];
  final vStride = input.bytesPerRow[2];
  final uPixelStride = input.bytesPerPixel[1] ?? 1;
  final vPixelStride = input.bytesPerPixel[2] ?? 1;

  var dst = ySize;
  for (var r = 0; r < uvHeight; r++) {
    final uRowStart = r * uStride;
    final vRowStart = r * vStride;
    for (var c = 0; c < uvWidth; c++) {
      out[dst++] = vPlane[vRowStart + c * vPixelStride];
      out[dst++] = uPlane[uRowStart + c * uPixelStride];
    }
  }
  return out;
}

cv.Mat _rotateToUpright(cv.Mat src, int sensorOrientation) {
  switch (sensorOrientation % 360) {
    case 90:
      return cv.rotate(src, cv.ROTATE_90_CLOCKWISE);
    case 180:
      return cv.rotate(src, cv.ROTATE_180);
    case 270:
      return cv.rotate(src, cv.ROTATE_90_COUNTERCLOCKWISE);
    default:
      return src;
  }
}

cv.Rect _percentRect(
  cv.Mat src,
  double leftPct,
  double topPct,
  double rightPct,
  double bottomPct,
) {
  final x = (src.cols * leftPct).round().clamp(0, src.cols - 2);
  final y = (src.rows * topPct).round().clamp(0, src.rows - 2);
  final right = (src.cols * rightPct).round().clamp(x + 2, src.cols);
  final bottom = (src.rows * bottomPct).round().clamp(y + 2, src.rows);
  return cv.Rect(x, y, right - x, bottom - y);
}
