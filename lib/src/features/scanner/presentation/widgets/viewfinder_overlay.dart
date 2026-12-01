import 'package:flutter/material.dart';

import '../../domain/entities/scan_mode.dart';
import '../../domain/entities/scanner_guide_geometry.dart';

class ViewfinderOverlay extends StatelessWidget {
  const ViewfinderOverlay({
    super.key,
    required this.mode,
    required this.isLocked,
  });

  final ScanMode mode;
  final bool isLocked;

  @override
  Widget build(BuildContext context) {
    return IgnorePointer(
      child: CustomPaint(
        size: Size.infinite,
        painter: _ViewfinderPainter(
          mode: mode,
          isLocked: isLocked,
        ),
      ),
    );
  }
}

class _ViewfinderPainter extends CustomPainter {
  const _ViewfinderPainter({
    required this.mode,
    required this.isLocked,
  });

  final ScanMode mode;
  final bool isLocked;

  @override
  void paint(Canvas canvas, Size size) {
    final guideRect = ScannerGuideGeometry.computeGuideRect(size, mode);
    final guideRRect = RRect.fromRectAndRadius(
      guideRect,
      const Radius.circular(14),
    );

    // Dim everything outside the viewfinder cutout.
    final overlayPath = Path()
      ..addRect(Offset.zero & size)
      ..addRRect(guideRRect)
      ..fillType = PathFillType.evenOdd;

    canvas.drawPath(
      overlayPath,
      Paint()..color = Colors.black.withValues(alpha: 0.52),
    );

    final accentColor = isLocked ? Colors.greenAccent : Colors.amberAccent;
    final borderPaint = Paint()
      ..color = accentColor
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.5;

    canvas.drawRRect(guideRRect, borderPaint);

    // For Graded mode, draw the distinct top ~22% slab label sub-box.
    if (mode == ScanMode.graded) {
      final labelBottom =
          guideRect.top + guideRect.height * ScannerGuideGeometry.gradedLabelHeightFraction;
      final labelRect = Rect.fromLTRB(
        guideRect.left + 4,
        guideRect.top + 4,
        guideRect.right - 4,
        labelBottom,
      );
      canvas.drawRRect(
        RRect.fromRectAndRadius(labelRect, const Radius.circular(8)),
        Paint()
          ..color = Colors.cyanAccent.withValues(alpha: 0.9)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.8,
      );

      final textPainter = TextPainter(
        text: const TextSpan(
          text: 'SLAB LABEL + BARCODE',
          style: TextStyle(
            color: Colors.cyanAccent,
            fontSize: 10,
            fontWeight: FontWeight.w700,
            letterSpacing: 0.8,
          ),
        ),
        textDirection: TextDirection.ltr,
      )..layout();
      textPainter.paint(
        canvas,
        Offset(labelRect.left + 8, labelRect.bottom - textPainter.height - 4),
      );
    }

    // Center focus reticle.
    final center = guideRect.center;
    final reticlePaint = Paint()
      ..color = Colors.white.withValues(alpha: 0.55)
      ..strokeWidth = 1.2;
    canvas.drawLine(
      Offset(center.dx - 10, center.dy),
      Offset(center.dx + 10, center.dy),
      reticlePaint,
    );
    canvas.drawLine(
      Offset(center.dx, center.dy - 10),
      Offset(center.dx, center.dy + 10),
      reticlePaint,
    );
  }

  @override
  bool shouldRepaint(covariant _ViewfinderPainter oldDelegate) {
    return oldDelegate.mode != mode || oldDelegate.isLocked != isLocked;
  }
}
