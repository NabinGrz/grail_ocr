import 'dart:io';
import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:opencv_dart/opencv_dart.dart' as cv;
import 'package:path/path.dart' as p;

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
const int kRoiMinHeightPx = 200;
const int kRoiUpscaleTargetHeightPx = 220;
const int kRoiMaxWidthPx = 1400;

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
    required this.inverted,
    required this.meanLuminance,
  });

  final VisionImagePayload rawGray;
  final VisionImagePayload clahe;
  final VisionImagePayload inverted;
  final double meanLuminance;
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

class CapturedPhotoInput {
  const CapturedPhotoInput({
    required this.previewAspectRatio,
    required this.normalizedGuide,
    required this.mode,
    this.photoPath,
    this.jpegBytes,
    this.outputDirectoryPath,
    this.sensorOrientation = 90,
    this.sharpnessThreshold = kDefaultSharpnessThreshold,
    this.glareThreshold = kDefaultGlareThreshold,
  }) : assert(
         photoPath != null || jpegBytes != null,
         'Either photoPath or jpegBytes must be provided.',
       );

  final String? photoPath;
  final Uint8List? jpegBytes;
  final String? outputDirectoryPath;
  final double previewAspectRatio;
  final NormalizedRect normalizedGuide;
  final ScanMode mode;
  final int sensorOrientation;
  final double sharpnessThreshold;
  final double glareThreshold;
}

class PreprocessedPhotoResult {
  const PreprocessedPhotoResult({
    required this.sharpnessScore,
    required this.glareRatio,
    required this.isBlurry,
    required this.hasGlare,
    required this.croppedCard,
    this.croppedCardJpegPath,
    this.topStrip,
    this.bottomStripTriPass,
    this.slabBarcodePayload,
    this.slabLabelTriPass,
  });

  final double sharpnessScore;
  final double glareRatio;
  final bool isBlurry;
  final bool hasGlare;
  final CroppedCardSnapshot croppedCard;
  final String? croppedCardJpegPath;
  final VisionImagePayload? topStrip;
  final TriPassPayload? bottomStripTriPass;
  final VisionImagePayload? slabBarcodePayload;
  final TriPassPayload? slabLabelTriPass;
}

class FramePreprocessor {
  const FramePreprocessor();

  Future<PreprocessedPhotoResult> preprocessCapturedPhoto(
    CapturedPhotoInput input,
  ) async {
    try {
      return await Isolate.run(() => _processPhotoInIsolate(input));
    } catch (error) {
      if (error is ScannerFailure) {
        rethrow;
      }
      throw ScannerFailure(
        kind: ScannerFailureKind.preprocessing,
        message: 'OpenCV photo preprocessing failed: $error',
        cause: error,
      );
    }
  }

  /// On-demand PNG encoding for the most recent capture when "Save Debug ROIs"
  /// is tapped — zero PNG encoding happens during normal capture flow.
  static Future<Map<String, Uint8List>> encodeDebugRoiPngs({
    required CroppedCardSnapshot croppedCard,
    required ScanMode mode,
    VisionImagePayload? topStrip,
    TriPassPayload? roiTriPass,
  }) async {
    try {
      return await Isolate.run(() {
        final out = <String, Uint8List>{};
        final cardMat = cv.Mat.fromList(
          croppedCard.height,
          croppedCard.width,
          cv.MatType.CV_8UC3,
          croppedCard.bgrBytes,
        );
        try {
          out['cropped_card.png'] = _encodePng(cardMat);
        } finally {
          cardMat.dispose();
        }

        void encodeGray(String filename, VisionImagePayload? payload) {
          if (payload == null) {
            return;
          }
          final grayBytes =
              payload.grayBytes ??
              ((payload.nv21Bytes != null &&
                      payload.nv21Bytes!.length >=
                          payload.width * payload.height)
                  ? Uint8List.sublistView(
                      payload.nv21Bytes!,
                      0,
                      payload.width * payload.height,
                    )
                  : null);
          if (grayBytes == null || grayBytes.isEmpty) {
            return;
          }
          final mat = cv.Mat.fromList(
            payload.height,
            payload.width,
            cv.MatType.CV_8UC1,
            grayBytes,
          );
          try {
            out[filename] = _encodePng(mat);
          } finally {
            mat.dispose();
          }
        }

        if (mode == ScanMode.raw) {
          encodeGray('top_strip.png', topStrip);
          encodeGray('bottom_strip_raw.png', roiTriPass?.rawGray);
          encodeGray('bottom_strip_clahe.png', roiTriPass?.clahe);
          encodeGray('bottom_strip_inverted.png', roiTriPass?.inverted);
        } else {
          encodeGray('slab_label_raw.png', roiTriPass?.rawGray);
          encodeGray('slab_label_clahe.png', roiTriPass?.clahe);
          encodeGray('slab_label_inverted.png', roiTriPass?.inverted);
        }

        return out;
      });
    } catch (error) {
      if (error is ScannerFailure) {
        rethrow;
      }
      throw ScannerFailure(
        kind: ScannerFailureKind.preprocessing,
        message: 'Failed to encode debug ROI PNGs: $error',
        cause: error,
      );
    }
  }

  /// Maps the on-screen viewfinder guide rectangle (rendered inside a
  /// `FittedBox(fit: BoxFit.cover)` viewport) into padded pixel coordinates in
  /// the upright decoded photo, adding `+4%` normalized padding on each side
  /// clamped to `[0.0, 1.0]`.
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
      visibleH = frameHeight.toDouble();
      visibleW = visibleH * previewAspectRatio;
      offsetX = (frameWidth - visibleW) / 2.0;
      offsetY = 0.0;
    } else {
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
    final right = (paddedRight * frameWidth).round().clamp(x + 2, frameWidth);
    final bottom = (paddedBottom * frameHeight).round().clamp(
      y + 2,
      frameHeight,
    );
    return cv.Rect(x, y, right - x, bottom - y);
  }

  /// Smart resolution normalization target size for `bottomStrip` and
  /// `slabLabel` ROIs: upscales height `< 200px` to `~220px`, downscales width
  /// `> 1400px` to `1400px`, and leaves intermediate sizes untouched.
  static (int width, int height)? computeSmartRoiTargetSize({
    required int width,
    required int height,
  }) {
    if (height <= 0 || width <= 0) {
      return null;
    }
    if (height < kRoiMinHeightPx) {
      final scale = kRoiUpscaleTargetHeightPx / height;
      final scaledW = (width * scale).round();
      if (scaledW > kRoiMaxWidthPx) {
        final cappedScale = kRoiMaxWidthPx / width;
        return (kRoiMaxWidthPx, math.max(32, (height * cappedScale).round()));
      }
      return (math.max(32, scaledW), kRoiUpscaleTargetHeightPx);
    }
    if (width > kRoiMaxWidthPx) {
      final scale = kRoiMaxWidthPx / width;
      return (kRoiMaxWidthPx, math.max(32, (height * scale).round()));
    }
    return null;
  }
}

PreprocessedPhotoResult _processPhotoInIsolate(CapturedPhotoInput input) {
  final rawBytes = input.jpegBytes ?? File(input.photoPath!).readAsBytesSync();
  final decoded = cv.imdecode(rawBytes, cv.IMREAD_COLOR);
  if (decoded.isEmpty) {
    decoded.dispose();
    throw const ScannerFailure(
      kind: ScannerFailureKind.preprocessing,
      message: 'Decoded captured photo was empty.',
    );
  }

  cv.Mat? fallbackRotated;
  cv.Mat? cardMat;
  cv.Mat? grayCard;
  cv.Mat? lap;

  try {
    // OpenCV 4 `cv.imdecode(..., IMREAD_COLOR)` honors EXIF orientation.
    // Fallback rotation only if an edge-case device omitted EXIF and the
    // aspect polarity disagrees with the preview viewport.
    final previewIsPortrait = input.previewAspectRatio < 1.0;
    final decodedIsLandscape = decoded.cols > decoded.rows;
    final needsOrientationFallback =
        (previewIsPortrait && decodedIsLandscape) ||
        (!previewIsPortrait &&
            !decodedIsLandscape &&
            decoded.rows > decoded.cols);
    final upright =
        needsOrientationFallback && (input.sensorOrientation % 360) != 0
        ? (fallbackRotated = _rotateToUpright(decoded, input.sensorOrientation))
        : decoded;

    final guideRect = FramePreprocessor.computePreviewToFrameCropRect(
      frameWidth: upright.cols,
      frameHeight: upright.rows,
      previewAspectRatio: input.previewAspectRatio,
      guide: input.normalizedGuide,
    );
    cardMat = upright.region(guideRect);

    grayCard = cv.cvtColor(cardMat, cv.COLOR_BGR2GRAY);
    lap = cv.laplacian(grayCard, cv.MatType.CV_64F);
    final (_, stddev) = cv.meanStdDev(lap);
    final sharpnessScore = stddev.val1 * stddev.val1;
    final isBlurry = sharpnessScore < input.sharpnessThreshold;

    final activeRoiRect = input.mode == ScanMode.graded
        ? _percentRect(grayCard, 0.02, 0.00, 0.98, 0.28)
        : _percentRect(grayCard, 0.00, 0.82, 1.00, 1.00);
    final glareRatio = _computeGlareRatio(grayCard, activeRoiRect);
    final hasGlare = glareRatio > input.glareThreshold;

    final (croppedCard, jpegBytes) = _captureAndEncodeCardJpeg(cardMat);
    String? croppedCardJpegPath;
    if (input.outputDirectoryPath != null) {
      final ts = DateTime.now().millisecondsSinceEpoch;
      final outPath = p.join(input.outputDirectoryPath!, 'grail_card_$ts.jpg');
      File(outPath).writeAsBytesSync(jpegBytes, flush: true);
      croppedCardJpegPath = outPath;
    }

    if (input.mode == ScanMode.graded) {
      final slabCrop = grayCard.region(activeRoiRect);
      try {
        final normalizedSlab = _normalizeRoiMat(slabCrop);
        try {
          final slabBarcodePayload = _matToPayload(normalizedSlab);
          final slabTriPass = _buildTriPassFromNormalizedGray(normalizedSlab);
          return PreprocessedPhotoResult(
            sharpnessScore: sharpnessScore,
            glareRatio: glareRatio,
            isBlurry: isBlurry,
            hasGlare: hasGlare,
            croppedCard: croppedCard,
            croppedCardJpegPath: croppedCardJpegPath,
            slabBarcodePayload: slabBarcodePayload,
            slabLabelTriPass: slabTriPass,
          );
        } finally {
          if (!identical(normalizedSlab, slabCrop)) {
            normalizedSlab.dispose();
          }
        }
      } finally {
        slabCrop.dispose();
      }
    }

    // Raw mode widened & unified ROIs
    final topRect = _percentRect(grayCard, 0.02, 0.00, 0.98, 0.20);
    final topCrop = grayCard.region(topRect);
    final bottomCrop = grayCard.region(activeRoiRect);

    cv.Mat? topResized;
    try {
      final topTargetMat = topCrop.cols > kRoiMaxWidthPx
          ? (topResized = cv.resize(topCrop, (
              kRoiMaxWidthPx,
              math.max(
                32,
                (topCrop.rows * kRoiMaxWidthPx / topCrop.cols).round(),
              ),
            ), interpolation: cv.INTER_LINEAR))
          : topCrop;
      final topPayload = _matToPayload(topTargetMat);

      final normalizedBottom = _normalizeRoiMat(bottomCrop);
      try {
        final bottomTriPass = _buildTriPassFromNormalizedGray(normalizedBottom);
        return PreprocessedPhotoResult(
          sharpnessScore: sharpnessScore,
          glareRatio: glareRatio,
          isBlurry: isBlurry,
          hasGlare: hasGlare,
          croppedCard: croppedCard,
          croppedCardJpegPath: croppedCardJpegPath,
          topStrip: topPayload,
          bottomStripTriPass: bottomTriPass,
        );
      } finally {
        if (!identical(normalizedBottom, bottomCrop)) {
          normalizedBottom.dispose();
        }
      }
    } finally {
      topResized?.dispose();
      topCrop.dispose();
      bottomCrop.dispose();
    }
  } finally {
    lap?.dispose();
    grayCard?.dispose();
    cardMat?.dispose();
    if (fallbackRotated != null && !identical(fallbackRotated, decoded)) {
      fallbackRotated.dispose();
    }
    decoded.dispose();
  }
}

cv.Mat _normalizeRoiMat(cv.Mat grayCrop) {
  final targetSize = FramePreprocessor.computeSmartRoiTargetSize(
    width: grayCrop.cols,
    height: grayCrop.rows,
  );
  if (targetSize == null) {
    return grayCrop;
  }
  return cv.resize(grayCrop, targetSize, interpolation: cv.INTER_LINEAR);
}

TriPassPayload _buildTriPassFromNormalizedGray(cv.Mat grayMat) {
  cv.CLAHE? clahe;
  cv.Mat? claheMat;
  cv.Mat? blurred;
  cv.Mat? enhanced;
  cv.Mat? inverted;

  try {
    final rawGrayPayload = _matToPayload(grayMat);

    clahe = cv.CLAHE.create(2.0, (8, 8));
    claheMat = clahe.apply(grayMat);
    blurred = cv.gaussianBlur(claheMat, (0, 0), 1.2);
    enhanced = cv.addWeighted(claheMat, 1.5, blurred, -0.5, 0.0);
    final clahePayload = _matToPayload(enhanced);

    final meanLuminance = cv.mean(grayMat).val1;
    inverted = cv.bitwiseNOT(grayMat);
    final invertedPayload = _matToPayload(inverted);

    return TriPassPayload(
      rawGray: rawGrayPayload,
      clahe: clahePayload,
      inverted: invertedPayload,
      meanLuminance: meanLuminance,
    );
  } finally {
    inverted?.dispose();
    enhanced?.dispose();
    blurred?.dispose();
    claheMat?.dispose();
    clahe?.dispose();
  }
}

(CroppedCardSnapshot, Uint8List) _captureAndEncodeCardJpeg(cv.Mat cardMat) {
  final maxDim = math.max(cardMat.cols, cardMat.rows);
  cv.Mat? resized;
  cv.Mat? continuousClone;
  final params = cv.VecI32.fromList([
    cv.IMWRITE_JPEG_QUALITY,
    kCroppedCardJpegQuality,
  ]);
  try {
    final targetMat = maxDim > kCroppedCardMaxEdgePx
        ? (resized = cv.resize(cardMat, (
            (cardMat.cols * kCroppedCardMaxEdgePx / maxDim).round(),
            (cardMat.rows * kCroppedCardMaxEdgePx / maxDim).round(),
          ), interpolation: cv.INTER_AREA))
        : (cardMat.isContinuous
              ? cardMat
              : (continuousClone = cardMat.clone()));

    final (ok, encoded) = cv.imencode('.jpg', targetMat, params: params);
    if (!ok) {
      throw const ScannerFailure(
        kind: ScannerFailureKind.preprocessing,
        message: 'Failed to JPEG-encode cropped card image.',
      );
    }

    final snapshot = CroppedCardSnapshot(
      bgrBytes: Uint8List.fromList(targetMat.data),
      width: targetMat.cols,
      height: targetMat.rows,
    );
    return (snapshot, encoded);
  } finally {
    params.dispose();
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

VisionImagePayload _matToPayload(cv.Mat mat, {int minDimension = 32}) {
  cv.Mat? upscaled;
  cv.Mat? trimmed;
  cv.Mat? grayMat;
  cv.Mat? continuousGray;

  try {
    final sized =
        (minDimension > 0 &&
            (mat.cols < minDimension || mat.rows < minDimension))
        ? (upscaled = cv.resize(mat, (
            math.max(mat.cols, minDimension),
            math.max(mat.rows, minDimension),
          ), interpolation: cv.INTER_LINEAR))
        : mat;

    // Guarantee even dimensions (>= 2) for Android NV21 YUV420 memory layout.
    final evenW = sized.cols.isEven ? sized.cols : math.max(2, sized.cols - 1);
    final evenH = sized.rows.isEven ? sized.rows : math.max(2, sized.rows - 1);
    final evenMat = (evenW != sized.cols || evenH != sized.rows)
        ? (trimmed = sized.region(cv.Rect(0, 0, evenW, evenH)))
        : sized;

    final gray = evenMat.channels == 1
        ? evenMat
        : (grayMat = cv.cvtColor(evenMat, cv.COLOR_BGR2GRAY));
    final contiguous = gray.isContinuous
        ? gray
        : (continuousGray = gray.clone());

    final ySize = evenW * evenH;
    final uvSize = ySize ~/ 2;
    final nv21 = Uint8List(ySize + uvSize);
    nv21.setRange(0, ySize, contiguous.data);
    nv21.fillRange(ySize, ySize + uvSize, 128);

    return VisionImagePayload(
      width: evenW,
      height: evenH,
      nv21Bytes: nv21,
      grayBytes: Uint8List.sublistView(nv21, 0, ySize),
    );
  } finally {
    continuousGray?.dispose();
    grayMat?.dispose();
    trimmed?.dispose();
    upscaled?.dispose();
  }
}

cv.Mat _rotateToUpright(cv.Mat src, int sensorOrientation) {
  switch (((sensorOrientation % 360) + 360) % 360) {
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
