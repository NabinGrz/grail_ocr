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
const double kDefaultLocalGlareThreshold = 0.18;
const double kGlarePixelLuminanceThreshold = 252.0;
const double kDarkRoiMeanLuminanceThreshold = 90.0;
const double kDarkCornerLuminanceThreshold = 115.0;
const double kCardCropPaddingNormalized = 0.04;
const double kCardSearchPaddingNormalized = 0.10;
const int kCroppedCardMaxEdgePx = 1024;
const int kCroppedCardJpegQuality = 88;
const int kRoiMinHeightPx = 200;
const int kRoiUpscaleTargetHeightPx = 220;
const int kRoiMaxWidthPx = 1400;
const int kCornerTargetHeightPx = 300;
const int kCornerBorderPadPx = 16;
const int kAutoCropWorkWidthPx = 480;
const double kAutoCropMinAreaFraction = 0.35;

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

class CornerTriPassPayload {
  const CornerTriPassPayload({
    required this.pass1,
    required this.pass2,
    required this.pass3,
    required this.pass1Label,
    required this.pass2Label,
    required this.pass3Label,
    required this.meanLuminance,
    required this.isDark,
    this.raw,
  });

  final VisionImagePayload pass1;
  final VisionImagePayload pass2;
  final VisionImagePayload pass3;
  final String pass1Label;
  final String pass2Label;
  final String pass3Label;
  final double meanLuminance;
  final bool isDark;
  final VisionImagePayload? raw;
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
    this.forcePaddleForBottom = false,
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
  final bool forcePaddleForBottom;
}

class PreprocessedPhotoResult {
  const PreprocessedPhotoResult({
    required this.sharpnessScore,
    required this.glareRatio,
    required this.isBlurry,
    required this.hasGlare,
    required this.cardAutoCropped,
    required this.croppedCard,
    this.localGlareRatio = 0.0,
    this.glareZone,
    this.zoneGlareRatios = const {},
    this.croppedCardJpegPath,
    this.topStrip,
    this.bottomLeftCorner,
    this.bottomRightCorner,
    this.bottomStripTriPass,
    this.slabBarcodePayload,
    this.slabLabelTriPass,
  });

  final double sharpnessScore;
  final double glareRatio;
  final bool isBlurry;
  final bool hasGlare;
  final bool cardAutoCropped;
  final CroppedCardSnapshot croppedCard;
  final double localGlareRatio;
  final String? glareZone;
  final Map<String, double> zoneGlareRatios;
  final String? croppedCardJpegPath;
  final VisionImagePayload? topStrip;
  final CornerTriPassPayload? bottomLeftCorner;
  final CornerTriPassPayload? bottomRightCorner;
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
    CornerTriPassPayload? bottomLeftCorner,
    CornerTriPassPayload? bottomRightCorner,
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
          encodeGray('bottom_left_pass1.png', bottomLeftCorner?.pass1);
          encodeGray('bottom_left_pass2.png', bottomLeftCorner?.pass2);
          encodeGray('bottom_left_pass3.png', bottomLeftCorner?.pass3);
          encodeGray('bottom_right_pass1.png', bottomRightCorner?.pass1);
          encodeGray('bottom_right_pass2.png', bottomRightCorner?.pass2);
          encodeGray('bottom_right_pass3.png', bottomRightCorner?.pass3);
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
  /// the upright decoded photo, clamped to `[0.0, 1.0]`.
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

  /// Smart resolution normalization target size for wide strips: upscales
  /// height `< 200px` to `~220px`, downscales width `> 1400px` to `1400px`,
  /// and leaves intermediate sizes untouched.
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

    final (detectedCard, cardAutoCropped) = _detectCardBoundaryOrFallback(
      upright: upright,
      previewAspectRatio: input.previewAspectRatio,
      guide: input.normalizedGuide,
      mode: input.mode,
    );
    cardMat = detectedCard;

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
      final slabLeftRect = _percentRect(grayCard, 0.02, 0.00, 0.64, 0.28);
      final slabRightRect = _percentRect(grayCard, 0.64, 0.00, 0.98, 0.28);
      final zoneGlareRatios = Map<String, double>.unmodifiable({
        'slabLeft': _computeGlareRatio(grayCard, slabLeftRect),
        'slabRight': _computeGlareRatio(grayCard, slabRightRect),
      });
      final (localGlareRatio, glareZone) = _summarizeZoneGlare(zoneGlareRatios);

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
            cardAutoCropped: cardAutoCropped,
            croppedCard: croppedCard,
            localGlareRatio: localGlareRatio,
            glareZone: glareZone,
            zoneGlareRatios: zoneGlareRatios,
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

    // Raw mode: topStrip + dedicated high-zoom corners + last-resort wide bottomStrip
    final topRect = _percentRect(grayCard, 0.02, 0.00, 0.98, 0.20);
    final blRect = _percentRect(grayCard, 0.02, 0.87, 0.50, 0.98);
    final brRect = _percentRect(grayCard, 0.50, 0.87, 0.98, 0.98);

    final topCrop = grayCard.region(topRect);
    final blCrop = grayCard.region(blRect);
    final brCrop = grayCard.region(brRect);
    final bottomCrop = grayCard.region(activeRoiRect);

    cv.Mat? topResized;
    try {
      final zoneGlareRatios = Map<String, double>.unmodifiable({
        'topStrip': _computeMatGlareRatio(topCrop),
        'bottomLeft': _computeMatGlareRatio(blCrop),
        'bottomRight': _computeMatGlareRatio(brCrop),
      });
      final (localGlareRatio, glareZone) = _summarizeZoneGlare(zoneGlareRatios);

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

      final bottomLeftCorner = _buildCornerTriPassPayload(blCrop);
      final bottomRightCorner = _buildCornerTriPassPayload(brCrop);

      final normalizedBottom = _normalizeRoiMat(bottomCrop);
      try {
        final bottomTriPass = _buildTriPassFromNormalizedGray(normalizedBottom);
        return PreprocessedPhotoResult(
          sharpnessScore: sharpnessScore,
          glareRatio: glareRatio,
          isBlurry: isBlurry,
          hasGlare: hasGlare,
          cardAutoCropped: cardAutoCropped,
          croppedCard: croppedCard,
          localGlareRatio: localGlareRatio,
          glareZone: glareZone,
          zoneGlareRatios: zoneGlareRatios,
          croppedCardJpegPath: croppedCardJpegPath,
          topStrip: topPayload,
          bottomLeftCorner: bottomLeftCorner,
          bottomRightCorner: bottomRightCorner,
          bottomStripTriPass: bottomTriPass,
        );
      } finally {
        if (!identical(normalizedBottom, bottomCrop)) {
          normalizedBottom.dispose();
        }
      }
    } finally {
      topResized?.dispose();
      bottomCrop.dispose();
      brCrop.dispose();
      blCrop.dispose();
      topCrop.dispose();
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

(cv.Mat, bool) _detectCardBoundaryOrFallback({
  required cv.Mat upright,
  required double previewAspectRatio,
  required NormalizedRect guide,
  required ScanMode mode,
}) {
  final searchRect = FramePreprocessor.computePreviewToFrameCropRect(
    frameWidth: upright.cols,
    frameHeight: upright.rows,
    previewAspectRatio: previewAspectRatio,
    guide: guide,
    paddingNormalized: kCardSearchPaddingNormalized,
  );
  final fallbackRect = FramePreprocessor.computePreviewToFrameCropRect(
    frameWidth: upright.cols,
    frameHeight: upright.rows,
    previewAspectRatio: previewAspectRatio,
    guide: guide,
    paddingNormalized: kCardCropPaddingNormalized,
  );

  final searchMat = upright.region(searchRect);
  cv.Mat? small;
  cv.Mat? gray;
  cv.Mat? blurred;
  cv.Mat? edges;
  cv.Mat? closeKernel;
  cv.Mat? closed;
  cv.Contours? contours;
  cv.VecVec4i? hierarchy;

  try {
    final workW = math.min(kAutoCropWorkWidthPx, searchMat.cols);
    final scale = workW / searchMat.cols;
    final workH = math.max(16, (searchMat.rows * scale).round());

    small = workW < searchMat.cols
        ? cv.resize(searchMat, (workW, workH), interpolation: cv.INTER_AREA)
        : searchMat.clone();
    gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY);
    blurred = cv.gaussianBlur(gray, (5, 5), 0);
    edges = cv.canny(blurred, 50, 150);
    closeKernel = cv.getStructuringElement(cv.MORPH_RECT, (5, 5));
    closed = cv.morphologyEx(edges, cv.MORPH_CLOSE, closeKernel);

    final (foundContours, foundHierarchy) = cv.findContours(
      closed,
      cv.RETR_EXTERNAL,
      cv.CHAIN_APPROX_SIMPLE,
    );
    contours = foundContours;
    hierarchy = foundHierarchy;

    final searchArea = workW * workH;
    final minArea = searchArea * kAutoCropMinAreaFraction;
    final minAspect = mode == ScanMode.graded ? 0.50 : 0.58;
    final maxAspect = mode == ScanMode.graded ? 0.72 : 0.82;

    double bestArea = 0;
    List<cv.Point2f>? bestOrderedQuad;
    int bestOutW = 0;
    int bestOutH = 0;

    for (var i = 0; i < contours.length; i++) {
      final contour = contours[i];
      final area = cv.contourArea(contour);
      if (area < minArea || area <= bestArea) {
        continue;
      }

      final peri = cv.arcLength(contour, true);
      final approx = cv.approxPolyDP(contour, 0.02 * peri, true);
      List<cv.Point2f>? rawPts;

      try {
        if (approx.length == 4) {
          rawPts = [
            for (final pt in approx) cv.Point2f(pt.x / scale, pt.y / scale),
          ];
        } else if (approx.length >= 4) {
          final minRect = cv.minAreaRect(contour);
          final rectArea = minRect.size.width * minRect.size.height;
          if (rectArea > 0 && area / rectArea >= 0.72) {
            final boxPts = minRect.points;
            try {
              rawPts = [
                for (final pt in boxPts) cv.Point2f(pt.x / scale, pt.y / scale),
              ];
            } finally {
              boxPts.dispose();
            }
          }
          minRect.dispose();
        }
      } finally {
        approx.dispose();
      }

      if (rawPts == null || rawPts.length != 4) {
        continue;
      }

      final ordered = _orderQuadCorners(rawPts);
      if (ordered == null) {
        continue;
      }

      final (tl, tr, br, bl) = ordered;
      final topW = _dist2f(tl, tr);
      final bottomW = _dist2f(bl, br);
      final leftH = _dist2f(tl, bl);
      final rightH = _dist2f(tr, br);
      final detectedW = math.max(topW, bottomW);
      final detectedH = math.max(leftH, rightH);

      if (detectedW < 80 || detectedH < 100) {
        continue;
      }

      final aspect = detectedW / detectedH;
      if (aspect < minAspect || aspect > maxAspect) {
        continue;
      }

      bestArea = area;
      bestOrderedQuad = [tl, tr, br, bl];
      bestOutW = detectedW.round().clamp(32, searchMat.cols);
      bestOutH = detectedH.round().clamp(32, searchMat.rows);
    }

    if (bestOrderedQuad != null) {
      final srcVec = cv.VecPoint2f.fromList(bestOrderedQuad);
      final dstVec = cv.VecPoint2f.fromList([
        cv.Point2f(0, 0),
        cv.Point2f((bestOutW - 1).toDouble(), 0),
        cv.Point2f((bestOutW - 1).toDouble(), (bestOutH - 1).toDouble()),
        cv.Point2f(0, (bestOutH - 1).toDouble()),
      ]);
      cv.Mat? transform;
      try {
        transform = cv.getPerspectiveTransform2f(srcVec, dstVec);
        final warped = cv.warpPerspective(
          searchMat,
          transform,
          (bestOutW, bestOutH),
          flags: cv.INTER_LINEAR,
          borderMode: cv.BORDER_REPLICATE,
        );
        return (warped, true);
      } finally {
        transform?.dispose();
        dstVec.dispose();
        srcVec.dispose();
      }
    }

    return (upright.region(fallbackRect), false);
  } finally {
    hierarchy?.dispose();
    contours?.dispose();
    closed?.dispose();
    closeKernel?.dispose();
    edges?.dispose();
    blurred?.dispose();
    gray?.dispose();
    small?.dispose();
    searchMat.dispose();
  }
}

(cv.Point2f, cv.Point2f, cv.Point2f, cv.Point2f)? _orderQuadCorners(
  List<cv.Point2f> pts,
) {
  if (pts.length != 4) {
    return null;
  }
  var tl = pts[0];
  var tr = pts[0];
  var br = pts[0];
  var bl = pts[0];
  var minSum = pts[0].x + pts[0].y;
  var maxSum = minSum;
  var maxDiff = pts[0].x - pts[0].y;
  var minDiff = maxDiff;

  for (var i = 1; i < 4; i++) {
    final pt = pts[i];
    final sum = pt.x + pt.y;
    final diff = pt.x - pt.y;
    if (sum < minSum) {
      minSum = sum;
      tl = pt;
    }
    if (sum > maxSum) {
      maxSum = sum;
      br = pt;
    }
    if (diff > maxDiff) {
      maxDiff = diff;
      tr = pt;
    }
    if (diff < minDiff) {
      minDiff = diff;
      bl = pt;
    }
  }

  final corners = [tl, tr, br, bl];
  for (var i = 0; i < 4; i++) {
    for (var j = i + 1; j < 4; j++) {
      if (_dist2f(corners[i], corners[j]) < 4.0) {
        return null;
      }
    }
  }
  return (tl, tr, br, bl);
}

double _dist2f(cv.Point2f a, cv.Point2f b) {
  final dx = a.x - b.x;
  final dy = a.y - b.y;
  return math.sqrt(dx * dx + dy * dy);
}

CornerTriPassPayload _buildCornerTriPassPayload(cv.Mat cornerCrop) {
  final meanLuminance = cv.mean(cornerCrop).val1;
  final edgeLuminance = _computeEdgeMeanLuminance(cornerCrop, meanLuminance);
  final targetW = math.max(
    32,
    math.min(
      kRoiMaxWidthPx,
      (cornerCrop.cols * kCornerTargetHeightPx / math.max(1, cornerCrop.rows))
          .round(),
    ),
  );

  cv.Mat? scaled;
  cv.Mat? padded;
  cv.Mat? inverted;
  cv.Mat? blurred;
  cv.Mat? erodeKernel;
  cv.Mat? eroded;
  cv.CLAHE? clahe;
  cv.Mat? claheHollow;
  cv.Mat? claheRaw;
  cv.Mat? rawBlurred;
  cv.Mat? unsharpRaw;

  try {
    scaled = cv.resize(cornerCrop, (
      targetW,
      kCornerTargetHeightPx,
    ), interpolation: cv.INTER_LINEAR);
    padded = cv.copyMakeBorder(
      scaled,
      kCornerBorderPadPx,
      kCornerBorderPadPx,
      kCornerBorderPadPx,
      kCornerBorderPadPx,
      cv.BORDER_CONSTANT,
      value: cv.Scalar(edgeLuminance, edgeLuminance, edgeLuminance, 0),
    );

    clahe = cv.CLAHE.create(2.0, (8, 8));
    claheRaw = clahe.apply(padded);
    rawBlurred = cv.gaussianBlur(claheRaw, (0, 0), 1.2);
    unsharpRaw = cv.addWeighted(claheRaw, 1.5, rawBlurred, -0.5, 0.0);
    final claheRawPayload = _matToPayload(unsharpRaw);

    inverted = cv.bitwiseNOT(padded);
    final invertedPayload = _matToPayload(inverted);

    final rawPayload = _matToPayload(padded);

    final isDark = meanLuminance < kDarkCornerLuminanceThreshold;
    if (isDark) {
      // Hollow-font thickener for dark foils (e.g. TG29/TG30):
      // invert -> 3x3 blur -> 2x2 erode (dark-on-white thickens strokes) -> CLAHE
      blurred = cv.gaussianBlur(inverted, (3, 3), 0);
      erodeKernel = cv.getStructuringElement(cv.MORPH_RECT, (2, 2));
      eroded = cv.erode(blurred, erodeKernel, iterations: 1);
      claheHollow = clahe.apply(eroded);
      final hollowPayload = _matToPayload(claheHollow);

      return CornerTriPassPayload(
        pass1: invertedPayload,
        pass2: hollowPayload,
        pass3: claheRawPayload,
        pass1Label: 'inverted',
        pass2Label: 'hollow_erode',
        pass3Label: 'clahe_raw',
        meanLuminance: meanLuminance,
        isDark: true,
        raw: rawPayload,
      );
    }

    return CornerTriPassPayload(
      pass1: rawPayload,
      pass2: claheRawPayload,
      pass3: invertedPayload,
      pass1Label: 'raw',
      pass2Label: 'clahe',
      pass3Label: 'inverted',
      meanLuminance: meanLuminance,
      isDark: false,
      raw: rawPayload,
    );
  } finally {
    unsharpRaw?.dispose();
    rawBlurred?.dispose();
    claheRaw?.dispose();
    claheHollow?.dispose();
    clahe?.dispose();
    eroded?.dispose();
    erodeKernel?.dispose();
    blurred?.dispose();
    inverted?.dispose();
    padded?.dispose();
    scaled?.dispose();
  }
}

double _computeEdgeMeanLuminance(cv.Mat grayCrop, double fallbackMean) {
  if (grayCrop.rows < 4 || grayCrop.cols < 4) {
    return fallbackMean;
  }
  final edgeBand = math.min(2, math.min(grayCrop.rows, grayCrop.cols) ~/ 2);
  cv.Mat? top;
  cv.Mat? bottom;
  cv.Mat? left;
  cv.Mat? right;
  try {
    top = grayCrop.region(cv.Rect(0, 0, grayCrop.cols, edgeBand));
    bottom = grayCrop.region(
      cv.Rect(0, grayCrop.rows - edgeBand, grayCrop.cols, edgeBand),
    );
    left = grayCrop.region(cv.Rect(0, 0, edgeBand, grayCrop.rows));
    right = grayCrop.region(
      cv.Rect(grayCrop.cols - edgeBand, 0, edgeBand, grayCrop.rows),
    );
    return (cv.mean(top).val1 +
            cv.mean(bottom).val1 +
            cv.mean(left).val1 +
            cv.mean(right).val1) /
        4.0;
  } finally {
    right?.dispose();
    left?.dispose();
    bottom?.dispose();
    top?.dispose();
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
  try {
    return _computeMatGlareRatio(roiGray);
  } finally {
    roiGray.dispose();
  }
}

double _computeMatGlareRatio(cv.Mat roiGray) {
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
  }
}

(double, String?) _summarizeZoneGlare(Map<String, double> zones) {
  String? maxZone;
  var maxRatio = 0.0;
  for (final entry in zones.entries) {
    if (maxZone == null || entry.value > maxRatio) {
      maxZone = entry.key;
      maxRatio = entry.value;
    }
  }
  return (maxRatio, maxZone);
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
