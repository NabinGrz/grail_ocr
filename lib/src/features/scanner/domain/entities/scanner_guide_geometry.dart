import 'dart:ui';

import '../entities/scan_mode.dart';

class ScannerGuideGeometry {
  const ScannerGuideGeometry._();

  static const double rawAspectRatio = 2.5 / 3.5;
  static const double gradedAspectRatio = 0.60;
  static const double gradedLabelHeightFraction = 0.22;

  /// Computes the guide rectangle in preview widget coordinates.
  static Rect computeGuideRect(Size viewportSize, ScanMode mode) {
    final viewW = viewportSize.width;
    final viewH = viewportSize.height;

    late double guideW;
    late double guideH;

    if (mode == ScanMode.raw) {
      guideW = viewW * 0.78;
      guideH = guideW / rawAspectRatio;
      final maxH = viewH * 0.70;
      if (guideH > maxH) {
        guideH = maxH;
        guideW = guideH * rawAspectRatio;
      }
    } else {
      guideH = viewH * 0.74;
      guideW = guideH * gradedAspectRatio;
      final maxW = viewW * 0.82;
      if (guideW > maxW) {
        guideW = maxW;
        guideH = guideW / gradedAspectRatio;
      }
    }

    final left = (viewW - guideW) / 2.0;
    final top = (viewH - guideH) * 0.46;
    return Rect.fromLTWH(left, top, guideW, guideH);
  }

  /// Normalized `[left, top, width, height]` of the guide within `viewportSize`.
  static Rect computeNormalizedGuideRect(Size viewportSize, ScanMode mode) {
    final rect = computeGuideRect(viewportSize, mode);
    return Rect.fromLTWH(
      rect.left / viewportSize.width,
      rect.top / viewportSize.height,
      rect.width / viewportSize.width,
      rect.height / viewportSize.height,
    );
  }
}
