import 'dart:io';
import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:opencv_dart/opencv_dart.dart' as cv;
import 'package:path/path.dart' as p;

import '../../domain/entities/scan_mode.dart';
import '../../domain/entities/scanner_failure.dart';
import '../../domain/services/on_device_vision_engine.dart';

class PixelRect {
  const PixelRect({
    required this.x,
    required this.y,
    required this.width,
    required this.height,
  });

  final int x;
  final int y;
  final int width;
  final int height;

  Map<String, int> toJson() => {
    'x': x,
    'y': y,
    'width': width,
    'height': height,
  };
}

class PreprocessDebugGeometry {
  const PreprocessDebugGeometry({
    required this.rawFrameWidth,
    required this.rawFrameHeight,
    required this.guideRect,
    required this.searchRect,
    required this.fallbackRect,
    required this.cardWidth,
    required this.cardHeight,
    required this.roiRectsInCard,
    this.warpQuadInSearch,
  });

  final int rawFrameWidth;
  final int rawFrameHeight;
  final PixelRect guideRect;
  final PixelRect searchRect;
  final PixelRect fallbackRect;
  final int cardWidth;
  final int cardHeight;
  final Map<String, PixelRect> roiRectsInCard;
  final List<List<double>>? warpQuadInSearch;
}

class CandidateContourDiag {
  const CandidateContourDiag({
    required this.rank,
    required this.areaFraction,
    required this.aspectRatio,
    required this.vertexCount,
    required this.accepted,
    required this.reason,
  });

  final int rank;
  final double areaFraction;
  final double? aspectRatio;
  final int vertexCount;
  final bool accepted;
  final String reason;

  String toLogString() {
    final ar = aspectRatio != null ? aspectRatio!.toStringAsFixed(2) : 'na';
    return '#$rank:a=${areaFraction.toStringAsFixed(2)}/ar=$ar/v=$vertexCount/$reason';
  }
}

const double kDefaultSharpnessThreshold = 40.0;
const double kDefaultGlareThreshold = 0.30;
const double kDefaultLocalGlareThreshold = 0.18;
const double kGlarePixelLuminanceThreshold = 252.0;
const double kDarkRoiMeanLuminanceThreshold = 90.0;
const double kDarkCornerLuminanceThreshold = 115.0;
const double kCardCropPaddingNormalized = 0.04;
const double kCardFallbackPaddingNormalized = 0.0;
const double kCardSearchPaddingNormalized = 0.04;
const int kCroppedCardMaxEdgePx = 1024;
const int kCroppedCardJpegQuality = 88;
const int kRoiMinHeightPx = 200;
const int kRoiUpscaleTargetHeightPx = 220;
const int kRoiMaxWidthPx = 1400;
const int kCornerTargetHeightPx = 300;
const int kCornerBorderPadPx = 16;
const int kTopStripBorderPadPx = 12;
const int kAutoCropWorkWidthPx = 480;
const double kAutoCropMinAreaFraction = 0.20;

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
    this.autoCropStrategy = 'fallback',
    this.autoCropFallbackReason = 'none',
    this.autoCropAreaFraction,
    this.autoCropAspectRatio,
    this.warpMinEdgeRatio,
    this.warpMinCornerAngleDeg,
    this.warpMaxCornerAngleDeg,
    this.blMeanLuma,
    this.brMeanLuma,
    this.roiMeanLuma,
    this.blIsDark,
    this.brIsDark,
    this.roiIsDark,
    this.topCandidateContours = const [],
    this.topStripSharpness,
    this.bottomStripSharpness,
    this.prepDecodeMs,
    this.prepCropMs,
    this.prepRoiMs,
    this.debugGeometry,
    this.croppedCardJpegPath,
    this.topStrip,
    this.topStripTriPass,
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
  final String autoCropStrategy;
  final String autoCropFallbackReason;
  final double? autoCropAreaFraction;
  final double? autoCropAspectRatio;
  final double? warpMinEdgeRatio;
  final double? warpMinCornerAngleDeg;
  final double? warpMaxCornerAngleDeg;
  final double? blMeanLuma;
  final double? brMeanLuma;
  final double? roiMeanLuma;
  final bool? blIsDark;
  final bool? brIsDark;
  final bool? roiIsDark;
  final List<CandidateContourDiag> topCandidateContours;
  final double? topStripSharpness;
  final double? bottomStripSharpness;
  final int? prepDecodeMs;
  final int? prepCropMs;
  final int? prepRoiMs;
  final PreprocessDebugGeometry? debugGeometry;
  final String? croppedCardJpegPath;
  final VisionImagePayload? topStrip;
  final TriPassPayload? topStripTriPass;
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
    String? filenamePrefix,
    bool includePassLabels = false,
    bool includeAnnotatedArtifacts = false,
    PreprocessDebugGeometry? debugGeometry,
    Uint8List? rawJpegBytes,
    double? previewAspectRatio,
    int sensorOrientation = 90,
  }) async {
    try {
      return await Isolate.run(() {
        final out = <String, Uint8List>{};
        String nameFor(String roiName, {String ext = 'png'}) =>
            (filenamePrefix == null || filenamePrefix.isEmpty)
            ? '$roiName.$ext'
            : '${filenamePrefix}_$roiName.$ext';

        String passName(String base, int passNum, String? label) {
          if (!includePassLabels) {
            return '${base}_pass$passNum';
          }
          final cleanLabel = (label ?? '').replaceAll(
            RegExp(r'[^a-zA-Z0-9_-]'),
            '',
          );
          final suffix = cleanLabel.isEmpty ? '' : '_$cleanLabel';
          return '${base}_pass$passNum$suffix';
        }

        final cardMat = cv.Mat.fromList(
          croppedCard.height,
          croppedCard.width,
          cv.MatType.CV_8UC3,
          croppedCard.bgrBytes,
        );
        try {
          out[nameFor('cropped_card')] = _encodePng(cardMat);
          if (includeAnnotatedArtifacts && debugGeometry != null) {
            final annotatedCard = cardMat.clone();
            try {
              final scaleX =
                  croppedCard.width / math.max(1, debugGeometry.cardWidth);
              final scaleY =
                  croppedCard.height / math.max(1, debugGeometry.cardHeight);
              final palette = <String, cv.Scalar>{
                'topStrip': cv.Scalar(0, 220, 255, 255),
                'bottomLeft': cv.Scalar(0, 255, 120, 255),
                'bottomRight': cv.Scalar(255, 200, 0, 255),
                'bottomStrip': cv.Scalar(255, 80, 255, 255),
                'slabLabel': cv.Scalar(255, 220, 0, 255),
                'slabLeft': cv.Scalar(0, 255, 120, 255),
                'slabRight': cv.Scalar(0, 180, 255, 255),
              };
              for (final entry in debugGeometry.roiRectsInCard.entries) {
                final r = entry.value;
                final scaledRect = cv.Rect(
                  (r.x * scaleX).round().clamp(0, croppedCard.width - 2),
                  (r.y * scaleY).round().clamp(0, croppedCard.height - 2),
                  math.max(2, (r.width * scaleX).round()),
                  math.max(2, (r.height * scaleY).round()),
                );
                final color =
                    palette[entry.key] ?? cv.Scalar(255, 255, 255, 255);
                _drawLabeledRect(annotatedCard, scaledRect, entry.key, color);
              }
              out[nameFor('debug_cropped_rois')] = _encodePng(annotatedCard);
            } finally {
              annotatedCard.dispose();
            }
          }
        } finally {
          cardMat.dispose();
        }

        if (includeAnnotatedArtifacts &&
            rawJpegBytes != null &&
            debugGeometry != null) {
          final decodedRaw = cv.imdecode(rawJpegBytes, cv.IMREAD_COLOR);
          if (!decodedRaw.isEmpty) {
            cv.Mat? rotatedRaw;
            try {
              final previewIsPortrait = (previewAspectRatio ?? 0.5) < 1.0;
              final decodedIsLandscape = decodedRaw.cols > decodedRaw.rows;
              final needsRotation =
                  (previewIsPortrait && decodedIsLandscape) ||
                  (!previewIsPortrait &&
                      !decodedIsLandscape &&
                      decodedRaw.rows > decodedRaw.cols);
              final uprightRaw = needsRotation && (sensorOrientation % 360) != 0
                  ? (rotatedRaw = _rotateToUpright(
                      decodedRaw,
                      sensorOrientation,
                    ))
                  : decodedRaw;
              final annotatedFrame = uprightRaw.clone();
              try {
                _drawLabeledRect(
                  annotatedFrame,
                  _pixelToCvRect(debugGeometry.searchRect),
                  'searchRect',
                  cv.Scalar(255, 255, 0, 255),
                );
                _drawLabeledRect(
                  annotatedFrame,
                  _pixelToCvRect(debugGeometry.fallbackRect),
                  'fallbackRect',
                  cv.Scalar(80, 255, 80, 255),
                );
                _drawLabeledRect(
                  annotatedFrame,
                  _pixelToCvRect(debugGeometry.guideRect),
                  'guideRect',
                  cv.Scalar(0, 215, 255, 255),
                );
                final quad = debugGeometry.warpQuadInSearch;
                if (quad != null && quad.length == 4) {
                  final sx = debugGeometry.searchRect.x;
                  final sy = debugGeometry.searchRect.y;
                  for (var i = 0; i < 4; i++) {
                    final a = quad[i];
                    final b = quad[(i + 1) % 4];
                    cv.line(
                      annotatedFrame,
                      cv.Point((sx + a[0]).round(), (sy + a[1]).round()),
                      cv.Point((sx + b[0]).round(), (sy + b[1]).round()),
                      cv.Scalar(255, 0, 255, 255),
                      thickness: 3,
                    );
                  }
                }
                final params = cv.VecI32.fromList([
                  cv.IMWRITE_JPEG_QUALITY,
                  90,
                ]);
                try {
                  final (ok, encoded) = cv.imencode(
                    '.jpg',
                    annotatedFrame,
                    params: params,
                  );
                  if (ok) {
                    out[nameFor('debug_frame_guides', ext: 'jpg')] = encoded;
                  }
                } finally {
                  params.dispose();
                }
              } finally {
                annotatedFrame.dispose();
              }

              final searchCvRect = _pixelToCvRect(debugGeometry.searchRect);
              if (searchCvRect.x >= 0 &&
                  searchCvRect.y >= 0 &&
                  searchCvRect.width > 0 &&
                  searchCvRect.height > 0 &&
                  searchCvRect.x + searchCvRect.width <= uprightRaw.cols &&
                  searchCvRect.y + searchCvRect.height <= uprightRaw.rows) {
                final searchMat = uprightRaw.region(searchCvRect);
                final analysis = _inspectSearchContours(
                  searchMat: searchMat,
                  mode: mode,
                );
                try {
                  out[nameFor('debug_canny_edges')] = _encodePng(
                    analysis.edges,
                  );
                  final contourOverlay = analysis.small.clone();
                  try {
                    _drawSearchContoursOverlay(contourOverlay, analysis);
                    out[nameFor('debug_search_contours')] = _encodePng(
                      contourOverlay,
                    );
                  } finally {
                    contourOverlay.dispose();
                  }
                } finally {
                  analysis.dispose();
                  searchMat.dispose();
                }
              }
            } finally {
              if (rotatedRaw != null && !identical(rotatedRaw, decodedRaw)) {
                rotatedRaw.dispose();
              }
              decodedRaw.dispose();
            }
          } else {
            decodedRaw.dispose();
          }
        }

        void encodeGray(String roiName, VisionImagePayload? payload) {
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
            out[nameFor(roiName)] = _encodePng(mat);
          } finally {
            mat.dispose();
          }
        }

        if (mode == ScanMode.raw) {
          encodeGray(includePassLabels ? 'topStrip' : 'top_strip', topStrip);
          final blBase = includePassLabels ? 'bottomLeft' : 'bottom_left';
          encodeGray(
            passName(blBase, 1, bottomLeftCorner?.pass1Label),
            bottomLeftCorner?.pass1,
          );
          encodeGray(
            passName(blBase, 2, bottomLeftCorner?.pass2Label),
            bottomLeftCorner?.pass2,
          );
          encodeGray(
            passName(blBase, 3, bottomLeftCorner?.pass3Label),
            bottomLeftCorner?.pass3,
          );
          final brBase = includePassLabels ? 'bottomRight' : 'bottom_right';
          encodeGray(
            passName(brBase, 1, bottomRightCorner?.pass1Label),
            bottomRightCorner?.pass1,
          );
          encodeGray(
            passName(brBase, 2, bottomRightCorner?.pass2Label),
            bottomRightCorner?.pass2,
          );
          encodeGray(
            passName(brBase, 3, bottomRightCorner?.pass3Label),
            bottomRightCorner?.pass3,
          );
          final stripBase = includePassLabels ? 'bottomStrip' : 'bottom_strip';
          encodeGray('${stripBase}_raw', roiTriPass?.rawGray);
          encodeGray('${stripBase}_clahe', roiTriPass?.clahe);
          encodeGray('${stripBase}_inverted', roiTriPass?.inverted);
        } else {
          final slabBase = includePassLabels ? 'slabLabel' : 'slab_label';
          encodeGray('${slabBase}_raw', roiTriPass?.rawGray);
          encodeGray('${slabBase}_clahe', roiTriPass?.clahe);
          encodeGray('${slabBase}_inverted', roiTriPass?.inverted);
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

  /// Reconstructs a [CapturedPhotoInput] from a saved `<prefix>_original_raw.jpg`
  /// path and the decoded `<prefix>_capture_meta.json` map for offline replay.
  static CapturedPhotoInput buildInputFromCaptureMeta({
    required String rawJpegPath,
    required Map<String, Object?> meta,
    String? outputDirectoryPath,
    bool forcePaddleForBottom = false,
  }) {
    final modeName = meta['mode'] as String? ?? 'raw';
    final mode = modeName == ScanMode.graded.name
        ? ScanMode.graded
        : ScanMode.raw;
    final previewAspectRatio =
        (meta['previewAspectRatio'] as num?)?.toDouble() ?? (390.0 / 844.0);
    final sensorOrientation =
        (meta['sensorOrientation'] as num?)?.toInt() ?? 90;
    final guideMap = meta['guideRect'] as Map<String, Object?>? ?? const {};
    final normMap = guideMap['normalized'] as Map<String, Object?>? ?? const {};
    return CapturedPhotoInput(
      photoPath: rawJpegPath,
      outputDirectoryPath: outputDirectoryPath,
      previewAspectRatio: previewAspectRatio,
      normalizedGuide: NormalizedRect(
        left: (normMap['left'] as num?)?.toDouble() ?? 0.11,
        top: (normMap['top'] as num?)?.toDouble() ?? 0.17,
        width: (normMap['width'] as num?)?.toDouble() ?? 0.78,
        height: (normMap['height'] as num?)?.toDouble() ?? 0.50,
      ),
      mode: mode,
      sensorOrientation: sensorOrientation,
      forcePaddleForBottom: forcePaddleForBottom,
    );
  }
}

PreprocessedPhotoResult _processPhotoInIsolate(CapturedPhotoInput input) {
  final decodeWatch = Stopwatch()..start();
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
    decodeWatch.stop();
    final prepDecodeMs = decodeWatch.elapsedMilliseconds;

    final cropWatch = Stopwatch()..start();
    final cropOutcome = _detectCardBoundaryOrFallback(
      upright: upright,
      previewAspectRatio: input.previewAspectRatio,
      guide: input.normalizedGuide,
      mode: input.mode,
    );
    cropWatch.stop();
    final prepCropMs = cropWatch.elapsedMilliseconds;

    final roiWatch = Stopwatch()..start();
    final cardAutoCropped = cropOutcome.autoCropped;
    cardMat = cropOutcome.cardMat;

    grayCard = cv.cvtColor(cardMat, cv.COLOR_BGR2GRAY);
    final sharpnessScore = _computeLaplacianSharpness(grayCard);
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
        final topStripSharpness = _computeLaplacianSharpness(slabCrop);
        final normalizedSlab = _normalizeRoiMat(slabCrop);
        try {
          final slabBarcodePayload = _matToPayload(normalizedSlab);
          final slabTriPass = _buildTriPassFromNormalizedGray(normalizedSlab);
          final debugGeometry = PreprocessDebugGeometry(
            rawFrameWidth: upright.cols,
            rawFrameHeight: upright.rows,
            guideRect: cropOutcome.guideRect,
            searchRect: cropOutcome.searchRect,
            fallbackRect: cropOutcome.fallbackRect,
            cardWidth: grayCard.cols,
            cardHeight: grayCard.rows,
            roiRectsInCard: Map<String, PixelRect>.unmodifiable({
              'slabLabel': _cvToPixelRect(activeRoiRect),
              'slabLeft': _cvToPixelRect(slabLeftRect),
              'slabRight': _cvToPixelRect(slabRightRect),
            }),
            warpQuadInSearch: cropOutcome.warpQuadInSearch,
          );
          roiWatch.stop();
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
            autoCropStrategy: cropOutcome.strategy,
            autoCropFallbackReason: cropOutcome.fallbackReason,
            autoCropAreaFraction: cropOutcome.areaFraction,
            autoCropAspectRatio: cropOutcome.aspectRatio,
            warpMinEdgeRatio: cropOutcome.warpMinEdgeRatio,
            warpMinCornerAngleDeg: cropOutcome.warpMinCornerAngleDeg,
            warpMaxCornerAngleDeg: cropOutcome.warpMaxCornerAngleDeg,
            roiMeanLuma: slabTriPass.meanLuminance,
            roiIsDark:
                slabTriPass.meanLuminance < kDarkRoiMeanLuminanceThreshold,
            topCandidateContours: cropOutcome.topCandidates,
            topStripSharpness: topStripSharpness,
            prepDecodeMs: prepDecodeMs,
            prepCropMs: prepCropMs,
            prepRoiMs: roiWatch.elapsedMilliseconds,
            debugGeometry: debugGeometry,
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
    final blRect = _percentRect(grayCard, 0.02, 0.85, 0.50, 0.98);
    final brRect = _percentRect(grayCard, 0.50, 0.84, 0.98, 0.98);

    final topCrop = grayCard.region(topRect);
    final blCrop = grayCard.region(blRect);
    final brCrop = grayCard.region(brRect);
    final bottomCrop = grayCard.region(activeRoiRect);

    cv.Mat? topPadded;
    try {
      final topStripSharpness = _computeLaplacianSharpness(topCrop);
      final bottomStripSharpness = _computeLaplacianSharpness(bottomCrop);
      final zoneGlareRatios = Map<String, double>.unmodifiable({
        'topStrip': _computeMatGlareRatio(topCrop),
        'bottomLeft': _computeMatGlareRatio(blCrop),
        'bottomRight': _computeMatGlareRatio(brCrop),
      });
      final (localGlareRatio, glareZone) = _summarizeZoneGlare(zoneGlareRatios);

      final normalizedTop = _normalizeRoiMat(topCrop);
      late final TriPassPayload topTriPass;
      try {
        final topEdgeLuma = _computeEdgeMeanLuminance(
          normalizedTop,
          cv.mean(normalizedTop).val1,
        );
        topPadded = cv.copyMakeBorder(
          normalizedTop,
          kTopStripBorderPadPx,
          kTopStripBorderPadPx,
          kTopStripBorderPadPx,
          kTopStripBorderPadPx,
          cv.BORDER_CONSTANT,
          value: cv.Scalar(topEdgeLuma, topEdgeLuma, topEdgeLuma, 0),
        );
        topTriPass = _buildTriPassFromNormalizedGray(topPadded);
      } finally {
        if (!identical(normalizedTop, topCrop)) {
          normalizedTop.dispose();
        }
      }
      final topPayload = topTriPass.rawGray;

      final bottomLeftCorner = _buildCornerTriPassPayload(blCrop);
      final bottomRightCorner = _buildCornerTriPassPayload(brCrop);

      final normalizedBottom = _normalizeRoiMat(bottomCrop);
      try {
        final bottomTriPass = _buildTriPassFromNormalizedGray(normalizedBottom);
        final debugGeometry = PreprocessDebugGeometry(
          rawFrameWidth: upright.cols,
          rawFrameHeight: upright.rows,
          guideRect: cropOutcome.guideRect,
          searchRect: cropOutcome.searchRect,
          fallbackRect: cropOutcome.fallbackRect,
          cardWidth: grayCard.cols,
          cardHeight: grayCard.rows,
          roiRectsInCard: Map<String, PixelRect>.unmodifiable({
            'topStrip': _cvToPixelRect(topRect),
            'bottomLeft': _cvToPixelRect(blRect),
            'bottomRight': _cvToPixelRect(brRect),
            'bottomStrip': _cvToPixelRect(activeRoiRect),
          }),
          warpQuadInSearch: cropOutcome.warpQuadInSearch,
        );
        roiWatch.stop();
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
          autoCropStrategy: cropOutcome.strategy,
          autoCropFallbackReason: cropOutcome.fallbackReason,
          autoCropAreaFraction: cropOutcome.areaFraction,
          autoCropAspectRatio: cropOutcome.aspectRatio,
          warpMinEdgeRatio: cropOutcome.warpMinEdgeRatio,
          warpMinCornerAngleDeg: cropOutcome.warpMinCornerAngleDeg,
          warpMaxCornerAngleDeg: cropOutcome.warpMaxCornerAngleDeg,
          blMeanLuma: bottomLeftCorner.meanLuminance,
          brMeanLuma: bottomRightCorner.meanLuminance,
          roiMeanLuma: bottomTriPass.meanLuminance,
          blIsDark: bottomLeftCorner.isDark,
          brIsDark: bottomRightCorner.isDark,
          roiIsDark:
              bottomTriPass.meanLuminance < kDarkRoiMeanLuminanceThreshold,
          topCandidateContours: cropOutcome.topCandidates,
          topStripSharpness: topStripSharpness,
          bottomStripSharpness: bottomStripSharpness,
          prepDecodeMs: prepDecodeMs,
          prepCropMs: prepCropMs,
          prepRoiMs: roiWatch.elapsedMilliseconds,
          debugGeometry: debugGeometry,
          croppedCardJpegPath: croppedCardJpegPath,
          topStrip: topPayload,
          topStripTriPass: topTriPass,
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
      topPadded?.dispose();
      bottomCrop.dispose();
      brCrop.dispose();
      blCrop.dispose();
      topCrop.dispose();
    }
  } finally {
    grayCard?.dispose();
    cardMat?.dispose();
    if (fallbackRotated != null && !identical(fallbackRotated, decoded)) {
      fallbackRotated.dispose();
    }
    decoded.dispose();
  }
}

class _AutoCropOutcome {
  const _AutoCropOutcome({
    required this.cardMat,
    required this.autoCropped,
    required this.strategy,
    required this.fallbackReason,
    required this.guideRect,
    required this.searchRect,
    required this.fallbackRect,
    this.topCandidates = const [],
    this.areaFraction,
    this.aspectRatio,
    this.warpMinEdgeRatio,
    this.warpMinCornerAngleDeg,
    this.warpMaxCornerAngleDeg,
    this.warpQuadInSearch,
  });

  final cv.Mat cardMat;
  final bool autoCropped;
  final String strategy;
  final String fallbackReason;
  final PixelRect guideRect;
  final PixelRect searchRect;
  final PixelRect fallbackRect;
  final List<CandidateContourDiag> topCandidates;
  final double? areaFraction;
  final double? aspectRatio;
  final double? warpMinEdgeRatio;
  final double? warpMinCornerAngleDeg;
  final double? warpMaxCornerAngleDeg;
  final List<List<double>>? warpQuadInSearch;
}

class _EvaluatedSearchContour {
  const _EvaluatedSearchContour({
    required this.contourIndex,
    required this.diag,
    this.orderedQuadInSearch,
    this.outW,
    this.outH,
    this.minEdgeRatio,
    this.minAngleDeg,
    this.maxAngleDeg,
  });

  final int contourIndex;
  final CandidateContourDiag diag;
  final List<cv.Point2f>? orderedQuadInSearch;
  final int? outW;
  final int? outH;
  final double? minEdgeRatio;
  final double? minAngleDeg;
  final double? maxAngleDeg;
}

void _evaluateContoursForMask({
    required cv.Mat small,
    required cv.Mat edgesOrMask,
    required ScanMode mode,
    required double scale,
    required int searchW,
    required int searchH,
    required int collectTopN,
    required double minFillRatio,
    required double maxAreaFraction,
    required List<_EvaluatedSearchContour> outEvaluated,
    required void Function(
      cv.Contours contours,
      cv.VecVec4i hierarchy,
      _EvaluatedSearchContour winner,
    ) onWinner,
    void Function(cv.Contours contours, cv.VecVec4i hierarchy)? onNoWinner,
  }) {
    final (contours, hierarchy) = cv.findContours(
      edgesOrMask,
      cv.RETR_EXTERNAL,
      cv.CHAIN_APPROX_SIMPLE,
    );

    final searchArea = small.cols * small.rows;
    final minArea = searchArea * kAutoCropMinAreaFraction;
    final maxArea = searchArea * maxAreaFraction;
    final minAspect = mode == ScanMode.graded ? 0.50 : 0.58;
    final maxAspect = mode == ScanMode.graded ? 0.72 : 0.82;

    final indexedAreas = [
      for (var i = 0; i < contours.length; i++)
        (index: i, area: cv.contourArea(contours[i])),
    ]..sort((a, b) => b.area.compareTo(a.area));

    _EvaluatedSearchContour? winner;

    for (var rankIdx = 0; rankIdx < indexedAreas.length; rankIdx++) {
      final entry = indexedAreas[rankIdx];
      final area = entry.area;
      if (rankIdx >= collectTopN && area < minArea) {
        break;
      }

      final contour = contours[entry.index];
      final areaFraction = searchArea > 0 ? area / searchArea : 0.0;
      final peri = cv.arcLength(contour, true);
      final approx = cv.approxPolyDP(contour, 0.02 * peri, true);
      final vertexCount = approx.length;

      double? bboxAspect;
      if (approx.isNotEmpty) {
        var minX = approx[0].x;
        var maxX = approx[0].x;
        var minY = approx[0].y;
        var maxY = approx[0].y;
        for (final pt in approx) {
          if (pt.x < minX) minX = pt.x;
          if (pt.x > maxX) maxX = pt.x;
          if (pt.y < minY) minY = pt.y;
          if (pt.y > maxY) maxY = pt.y;
        }
        final bh = maxY - minY;
        if (bh > 0) {
          bboxAspect = (maxX - minX) / bh;
        }
      }

      List<cv.Point2f>? rawPts;
      try {
        if (area >= minArea && area <= maxArea) {
          final minRect = cv.minAreaRect(contour);
          final rectArea = minRect.size.width * minRect.size.height;
          final fillRatio = rectArea > 0 ? area / rectArea : 0.0;
          if (approx.length == 4 && fillRatio >= minFillRatio * 0.85) {
            rawPts = [
              for (final pt in approx) cv.Point2f(pt.x / scale, pt.y / scale),
            ];
          } else if (approx.length >= 4 && fillRatio >= minFillRatio) {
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

      final rank = rankIdx + 1;
      if (area < minArea) {
        outEvaluated.add(
          _EvaluatedSearchContour(
            contourIndex: entry.index,
            diag: CandidateContourDiag(
              rank: rank,
              areaFraction: areaFraction,
              aspectRatio: bboxAspect,
              vertexCount: vertexCount,
              accepted: false,
              reason: 'area_too_small',
            ),
          ),
        );
        continue;
      }

      if (area > maxArea) {
        outEvaluated.add(
          _EvaluatedSearchContour(
            contourIndex: entry.index,
            diag: CandidateContourDiag(
              rank: rank,
              areaFraction: areaFraction,
              aspectRatio: bboxAspect,
              vertexCount: vertexCount,
              accepted: false,
              reason: 'area_too_large',
            ),
          ),
        );
        continue;
      }

      if (rawPts == null || rawPts.length != 4) {
        outEvaluated.add(
          _EvaluatedSearchContour(
            contourIndex: entry.index,
            diag: CandidateContourDiag(
              rank: rank,
              areaFraction: areaFraction,
              aspectRatio: bboxAspect,
              vertexCount: vertexCount,
              accepted: false,
              reason: 'quad_rejected',
            ),
          ),
        );
        continue;
      }

      final ordered = _orderQuadCorners(rawPts);
      if (ordered == null) {
        outEvaluated.add(
          _EvaluatedSearchContour(
            contourIndex: entry.index,
            diag: CandidateContourDiag(
              rank: rank,
              areaFraction: areaFraction,
              aspectRatio: bboxAspect,
              vertexCount: vertexCount,
              accepted: false,
              reason: 'quad_rejected',
            ),
          ),
        );
        continue;
      }

      final (tl, tr, br, bl) = ordered;
      final topW = _dist2f(tl, tr);
      final bottomW = _dist2f(bl, br);
      final leftH = _dist2f(tl, bl);
      final rightH = _dist2f(tr, br);
      final detectedW = math.max(topW, bottomW);
      final detectedH = math.max(leftH, rightH);
      final quadAspect = detectedH > 0 ? detectedW / detectedH : bboxAspect;

      if (detectedW < 80 || detectedH < 100) {
        outEvaluated.add(
          _EvaluatedSearchContour(
            contourIndex: entry.index,
            diag: CandidateContourDiag(
              rank: rank,
              areaFraction: areaFraction,
              aspectRatio: quadAspect,
              vertexCount: vertexCount,
              accepted: false,
              reason: 'min_size',
            ),
          ),
        );
        continue;
      }

      final aspect = detectedW / detectedH;
      if (aspect < minAspect || aspect > maxAspect) {
        outEvaluated.add(
          _EvaluatedSearchContour(
            contourIndex: entry.index,
            diag: CandidateContourDiag(
              rank: rank,
              areaFraction: areaFraction,
              aspectRatio: aspect,
              vertexCount: vertexCount,
              accepted: false,
              reason: 'aspect_out_of_range',
            ),
          ),
        );
        continue;
      }

      if (winner != null) {
        outEvaluated.add(
          _EvaluatedSearchContour(
            contourIndex: entry.index,
            diag: CandidateContourDiag(
              rank: rank,
              areaFraction: areaFraction,
              aspectRatio: aspect,
              vertexCount: vertexCount,
              accepted: false,
              reason: 'smaller_than_best',
            ),
          ),
        );
        continue;
      }

      final wRatio = math.min(topW, bottomW) / math.max(1e-6, detectedW);
      final hRatio = math.min(leftH, rightH) / math.max(1e-6, detectedH);
      final (minAngle, maxAngle) = _computeCornerAnglesDeg([tl, tr, br, bl]);
      final outW = detectedW.round().clamp(32, searchW);
      final outH = detectedH.round().clamp(32, searchH);

      final acceptedEval = _EvaluatedSearchContour(
        contourIndex: entry.index,
        diag: CandidateContourDiag(
          rank: rank,
          areaFraction: areaFraction,
          aspectRatio: aspect,
          vertexCount: vertexCount,
          accepted: true,
          reason: 'accepted',
        ),
        orderedQuadInSearch: [tl, tr, br, bl],
        outW: outW,
        outH: outH,
        minEdgeRatio: math.min(wRatio, hRatio),
        minAngleDeg: minAngle,
        maxAngleDeg: maxAngle,
      );
      winner = acceptedEval;
      outEvaluated.add(acceptedEval);
    }

    if (winner != null) {
      onWinner(contours, hierarchy, winner);
    } else if (onNoWinner != null) {
      onNoWinner(contours, hierarchy);
    } else {
      hierarchy.dispose();
      contours.dispose();
    }
  }

class _SearchContourAnalysis {
  const _SearchContourAnalysis({
    required this.small,
    required this.edges,
    required this.contours,
    required this.hierarchy,
    required this.evaluated,
    required this.winner,
    required this.searchArea,
    required this.strategy,
  });

  final cv.Mat small;
  final cv.Mat edges;
  final cv.Contours contours;
  final cv.VecVec4i hierarchy;
  final List<_EvaluatedSearchContour> evaluated;
  final _EvaluatedSearchContour? winner;
  final int searchArea;
  final String strategy;

  void dispose() {
    hierarchy.dispose();
    contours.dispose();
    edges.dispose();
    small.dispose();
  }
}

double _computeLaplacianSharpness(cv.Mat gray) {
  final lap = cv.laplacian(gray, cv.MatType.CV_64F);
  try {
    final (_, stddev) = cv.meanStdDev(lap);
    return stddev.val1 * stddev.val1;
  } finally {
    lap.dispose();
  }
}

_SearchContourAnalysis _inspectSearchContours({
  required cv.Mat searchMat,
  required ScanMode mode,
  int collectTopN = 3,
}) {
  final workW = math.min(kAutoCropWorkWidthPx, searchMat.cols);
  final scale = workW / searchMat.cols;
  final workH = math.max(16, (searchMat.rows * scale).round());

  final small = workW < searchMat.cols
      ? cv.resize(searchMat, (workW, workH), interpolation: cv.INTER_AREA)
      : searchMat.clone();
  final gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY);
  final blurred = cv.gaussianBlur(gray, (5, 5), 0);
  final edges = cv.canny(blurred, 50, 150);
  final closeKernel = cv.getStructuringElement(cv.MORPH_RECT, (5, 5));
  final closed = cv.morphologyEx(edges, cv.MORPH_CLOSE, closeKernel);

  final searchArea = workW * workH;
  final cannyEvaluated = <_EvaluatedSearchContour>[];
  cv.Contours? cannyContours;
  cv.VecVec4i? cannyHierarchy;
  _EvaluatedSearchContour? cannyWinner;

  _evaluateContoursForMask(
    small: small,
    edgesOrMask: closed,
    mode: mode,
    scale: scale,
    searchW: searchMat.cols,
    searchH: searchMat.rows,
    collectTopN: collectTopN,
    minFillRatio: 0.72,
    maxAreaFraction: 0.99,
    outEvaluated: cannyEvaluated,
    onWinner: (contours, hierarchy, winner) {
      cannyContours = contours;
      cannyHierarchy = hierarchy;
      cannyWinner = winner;
    },
    onNoWinner: (contours, hierarchy) {
      cannyContours = contours;
      cannyHierarchy = hierarchy;
    },
  );

  gray.dispose();
  blurred.dispose();
  closed.dispose();

  if (cannyWinner != null) {
    closeKernel.dispose();
    return _SearchContourAnalysis(
      small: small,
      edges: edges,
      contours: cannyContours!,
      hierarchy: cannyHierarchy!,
      evaluated: cannyEvaluated,
      winner: cannyWinner,
      searchArea: searchArea,
      strategy: 'canny',
    );
  }

  // Fallback Strategy 2: Lab (b* chroma & L* luma) Otsu segmentation for cards
  // on textured wood or low-edge dark borders where Canny breaks open.
  final lab = cv.cvtColor(small, cv.COLOR_BGR2Lab);
  final labChannels = cv.split(lab);
  cv.Mat? bMed;
  cv.Mat? lMed;
  try {
    bMed = cv.medianBlur(labChannels[2], 5);
    lMed = cv.medianBlur(labChannels[0], 5);

    final candidates = <(String strategy, cv.Mat src, int threshType)>[
      ('lab_b_otsu_inv', bMed, cv.THRESH_BINARY_INV | cv.THRESH_OTSU),
      ('lab_b_otsu', bMed, cv.THRESH_BINARY | cv.THRESH_OTSU),
      ('lab_l_otsu', lMed, cv.THRESH_BINARY | cv.THRESH_OTSU),
      ('lab_l_otsu_inv', lMed, cv.THRESH_BINARY_INV | cv.THRESH_OTSU),
    ];

    for (final (stratName, channel, threshType) in candidates) {
      final (_, thresh) = cv.threshold(channel, 0, 255, threshType);
      final opened = cv.morphologyEx(thresh, cv.MORPH_OPEN, closeKernel);
      final cleaned = cv.morphologyEx(opened, cv.MORPH_CLOSE, closeKernel);
      thresh.dispose();
      opened.dispose();

      final otsuEvaluated = <_EvaluatedSearchContour>[];
      cv.Contours? otsuContours;
      cv.VecVec4i? otsuHierarchy;
      _EvaluatedSearchContour? otsuWinner;

      _evaluateContoursForMask(
        small: small,
        edgesOrMask: cleaned,
        mode: mode,
        scale: scale,
        searchW: searchMat.cols,
        searchH: searchMat.rows,
        collectTopN: collectTopN,
        minFillRatio: 0.80,
        maxAreaFraction: 0.90,
        outEvaluated: otsuEvaluated,
        onWinner: (contours, hierarchy, winner) {
          otsuContours = contours;
          otsuHierarchy = hierarchy;
          otsuWinner = winner;
        },
      );

      if (otsuWinner != null) {
        cannyHierarchy?.dispose();
        cannyContours?.dispose();
        edges.dispose();
        closeKernel.dispose();
        return _SearchContourAnalysis(
          small: small,
          edges: cleaned,
          contours: otsuContours!,
          hierarchy: otsuHierarchy!,
          evaluated: otsuEvaluated,
          winner: otsuWinner,
          searchArea: searchArea,
          strategy: stratName,
        );
      }
      cleaned.dispose();
    }
  } finally {
    lMed?.dispose();
    bMed?.dispose();
    for (final ch in labChannels) {
      ch.dispose();
    }
    lab.dispose();
  }

  closeKernel.dispose();
  return _SearchContourAnalysis(
    small: small,
    edges: edges,
    contours: cannyContours!,
    hierarchy: cannyHierarchy!,
    evaluated: cannyEvaluated,
    winner: null,
    searchArea: searchArea,
    strategy: 'canny',
  );
}

void _drawSearchContoursOverlay(
  cv.Mat contourOverlay,
  _SearchContourAnalysis analysis,
) {
  final rejectedPalette = [
    cv.Scalar(0, 0, 255, 255),
    cv.Scalar(0, 165, 255, 255),
    cv.Scalar(0, 255, 255, 255),
  ];
  final maxToDraw = math.min(5, analysis.evaluated.length);
  for (var i = 0; i < maxToDraw; i++) {
    final item = analysis.evaluated[i];
    final diag = item.diag;
    final color = diag.accepted
        ? cv.Scalar(0, 255, 0, 255)
        : (i < rejectedPalette.length
              ? rejectedPalette[i]
              : cv.Scalar(180, 180, 180, 255));
    cv.drawContours(
      contourOverlay,
      analysis.contours,
      item.contourIndex,
      color,
      thickness: diag.accepted ? 3 : 2,
      hierarchy: analysis.hierarchy,
      maxLevel: 0,
    );
    final ar = diag.aspectRatio != null
        ? diag.aspectRatio!.toStringAsFixed(2)
        : 'na';
    final label =
        '#${diag.rank} a=${diag.areaFraction.toStringAsFixed(2)} ar=$ar v=${diag.vertexCount} ${diag.reason}';
    final y = (22 + i * 20).clamp(18, math.max(18, contourOverlay.rows - 6));
    cv.putText(
      contourOverlay,
      label,
      cv.Point(8, y.toInt()),
      cv.FONT_HERSHEY_SIMPLEX,
      0.45,
      color,
      thickness: 1,
    );
  }
}

_AutoCropOutcome _detectCardBoundaryOrFallback({
  required cv.Mat upright,
  required double previewAspectRatio,
  required NormalizedRect guide,
  required ScanMode mode,
}) {
  final guideRect = FramePreprocessor.computePreviewToFrameCropRect(
    frameWidth: upright.cols,
    frameHeight: upright.rows,
    previewAspectRatio: previewAspectRatio,
    guide: guide,
    paddingNormalized: 0.0,
  );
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
    paddingNormalized: kCardFallbackPaddingNormalized,
  );
  final guidePixelRect = _cvToPixelRect(guideRect);
  final searchPixelRect = _cvToPixelRect(searchRect);
  final fallbackPixelRect = _cvToPixelRect(fallbackRect);

  final searchMat = upright.region(searchRect);
  final analysis = _inspectSearchContours(searchMat: searchMat, mode: mode);

  try {
    final topCandidates = analysis.evaluated
        .take(3)
        .map((e) => e.diag)
        .toList(growable: false);
    final winner = analysis.winner;

    if (winner != null &&
        winner.orderedQuadInSearch != null &&
        winner.outW != null &&
        winner.outH != null) {
      final srcVec = cv.VecPoint2f.fromList(winner.orderedQuadInSearch!);
      final dstVec = cv.VecPoint2f.fromList([
        cv.Point2f(0, 0),
        cv.Point2f((winner.outW! - 1).toDouble(), 0),
        cv.Point2f(
          (winner.outW! - 1).toDouble(),
          (winner.outH! - 1).toDouble(),
        ),
        cv.Point2f(0, (winner.outH! - 1).toDouble()),
      ]);
      cv.Mat? transform;
      try {
        transform = cv.getPerspectiveTransform2f(srcVec, dstVec);
        final warped = cv.warpPerspective(
          searchMat,
          transform,
          (winner.outW!, winner.outH!),
          flags: cv.INTER_LINEAR,
          borderMode: cv.BORDER_REPLICATE,
        );
        return _AutoCropOutcome(
          cardMat: warped,
          autoCropped: true,
          strategy: analysis.strategy,
          fallbackReason: 'none',
          guideRect: guidePixelRect,
          searchRect: searchPixelRect,
          fallbackRect: fallbackPixelRect,
          topCandidates: topCandidates,
          areaFraction: winner.diag.areaFraction,
          aspectRatio: winner.diag.aspectRatio,
          warpMinEdgeRatio: winner.minEdgeRatio,
          warpMinCornerAngleDeg: winner.minAngleDeg,
          warpMaxCornerAngleDeg: winner.maxAngleDeg,
          warpQuadInSearch: [
            for (final pt in winner.orderedQuadInSearch!) [pt.x, pt.y],
          ],
        );
      } finally {
        transform?.dispose();
        dstVec.dispose();
        srcVec.dispose();
      }
    }

    final largestRejected = analysis.evaluated.isNotEmpty
        ? analysis.evaluated.first.diag
        : null;
    final fallbackReason = largestRejected?.reason ?? 'no_contours';
    final fallbackAspect = fallbackReason == 'aspect_out_of_range'
        ? largestRejected?.aspectRatio
        : null;

    return _AutoCropOutcome(
      cardMat: upright.region(fallbackRect),
      autoCropped: false,
      strategy: 'fallback',
      fallbackReason: fallbackReason,
      guideRect: guidePixelRect,
      searchRect: searchPixelRect,
      fallbackRect: fallbackPixelRect,
      topCandidates: topCandidates,
      areaFraction: largestRejected?.areaFraction,
      aspectRatio: fallbackAspect,
    );
  } finally {
    analysis.dispose();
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

PixelRect _cvToPixelRect(cv.Rect rect) =>
    PixelRect(x: rect.x, y: rect.y, width: rect.width, height: rect.height);

cv.Rect _pixelToCvRect(PixelRect rect) =>
    cv.Rect(rect.x, rect.y, rect.width, rect.height);

void _drawLabeledRect(cv.Mat img, cv.Rect rect, String label, cv.Scalar color) {
  cv.rectangle(img, rect, color, thickness: 2);
  final labelX = rect.x.clamp(2, math.max(2, img.cols - 80)).toInt();
  final labelY = rect.y > 22
      ? rect.y - 6
      : (rect.y + 18).clamp(14, math.max(14, img.rows - 4)).toInt();
  cv.putText(
    img,
    label,
    cv.Point(labelX, labelY),
    cv.FONT_HERSHEY_SIMPLEX,
    0.55,
    color,
    thickness: 2,
  );
}

(double minAngleDeg, double maxAngleDeg) _computeCornerAnglesDeg(
  List<cv.Point2f> quad,
) {
  var minDeg = 180.0;
  var maxDeg = 0.0;
  for (var i = 0; i < 4; i++) {
    final prev = quad[(i + 3) % 4];
    final curr = quad[i];
    final next = quad[(i + 1) % 4];
    final v1x = prev.x - curr.x;
    final v1y = prev.y - curr.y;
    final v2x = next.x - curr.x;
    final v2y = next.y - curr.y;
    final len1 = math.sqrt(v1x * v1x + v1y * v1y);
    final len2 = math.sqrt(v2x * v2x + v2y * v2y);
    if (len1 < 1e-6 || len2 < 1e-6) {
      return (0.0, 180.0);
    }
    final cosTheta = ((v1x * v2x + v1y * v2y) / (len1 * len2)).clamp(-1.0, 1.0);
    final deg = math.acos(cosTheta) * 180.0 / math.pi;
    if (deg < minDeg) minDeg = deg;
    if (deg > maxDeg) maxDeg = deg;
  }
  return (minDeg, maxDeg);
}
