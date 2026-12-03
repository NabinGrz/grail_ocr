import 'package:flutter/material.dart';

import '../../data/vision/frame_preprocessor.dart';
import '../../domain/entities/scanner_debug_metrics.dart';

class DebugMetricsOverlay extends StatelessWidget {
  const DebugMetricsOverlay({
    super.key,
    required this.metrics,
    required this.onSaveDebugRois,
    this.hasDebugSnapshots = false,
    this.savedDebugRoisPath,
    this.onShareDebugRois,
    this.forcePaddleForBottom = false,
    this.onToggleForcePaddle,
  });

  final ScannerDebugMetrics metrics;
  final VoidCallback onSaveDebugRois;
  final bool hasDebugSnapshots;
  final String? savedDebugRoisPath;
  final VoidCallback? onShareDebugRois;
  final bool forcePaddleForBottom;
  final VoidCallback? onToggleForcePaddle;

  @override
  Widget build(BuildContext context) {
    final roiSummary = metrics.roiOcrTexts.entries
        .map((e) => '${e.key}: "${e.value.replaceAll('\n', ' ').trim()}"')
        .join('\n');

    final qualityLabel = metrics.isBlurry
        ? 'BLUR WARN'
        : metrics.hasGlare
        ? 'GLARE WARN'
        : 'OK';

    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(10),
      decoration: BoxDecoration(
        color: Colors.black.withValues(alpha: 0.80),
        borderRadius: BorderRadius.circular(10),
        border: Border.all(
          color: (metrics.isBlurry || metrics.hasGlare)
              ? Colors.orangeAccent
              : Colors.white24,
        ),
      ),
      child: DefaultTextStyle(
        style: const TextStyle(
          color: Colors.white,
          fontSize: 11,
          fontFamily: 'monospace',
          height: 1.3,
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: [
            Row(
              children: [
                Expanded(
                  child: Text(
                    '[$qualityLabel] Sharp: ${metrics.sharpnessScore.toStringAsFixed(1)}'
                    '${_buildRoiSharpnessSuffix(metrics)} | '
                    'Glare: ${(metrics.glareRatio * 100).toStringAsFixed(1)}%',
                    style: TextStyle(
                      color: (metrics.isBlurry || metrics.hasGlare)
                          ? Colors.orangeAccent
                          : Colors.greenAccent,
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                ),
                TextButton.icon(
                  onPressed: hasDebugSnapshots ? onSaveDebugRois : null,
                  style: TextButton.styleFrom(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 8,
                      vertical: 4,
                    ),
                    minimumSize: Size.zero,
                    tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                    foregroundColor: Colors.cyanAccent,
                  ),
                  icon: const Icon(Icons.save_alt, size: 14),
                  label: const Text(
                    'Save Debug ROIs',
                    style: TextStyle(fontSize: 11),
                  ),
                ),
                if (onShareDebugRois != null) ...[
                  const SizedBox(width: 4),
                  TextButton.icon(
                    onPressed: hasDebugSnapshots ? onShareDebugRois : null,
                    style: TextButton.styleFrom(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 6,
                        vertical: 4,
                      ),
                      minimumSize: Size.zero,
                      tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                      foregroundColor: Colors.amberAccent,
                    ),
                    icon: const Icon(Icons.share, size: 14),
                    label: const Text('Share', style: TextStyle(fontSize: 11)),
                  ),
                ],
              ],
            ),
            Text(
              'Timing: prep ${metrics.prepMs}ms'
              '${_buildPrepBreakdownSuffix(metrics)} | '
              'ocr ${metrics.ocrMs}ms '
              '(${metrics.ocrPasses}p) | total ${metrics.totalMs}ms | '
              'autoCrop=${metrics.cardAutoCropped ? "YES" : "NO"}'
              '${metrics.activeBottomPass != null ? " | pass: ${metrics.activeBottomPass}" : ""}',
            ),
            if (metrics.glareZone != null || metrics.localGlareRatio > 0)
              Text(
                'LocalGlare: max ${(metrics.localGlareRatio * 100).toStringAsFixed(1)}% '
                '@${metrics.glareZone ?? "-"}'
                '${metrics.localGlareRatio > kDefaultLocalGlareThreshold ? " (would flag)" : ""}',
                style: TextStyle(
                  color: metrics.localGlareRatio > kDefaultLocalGlareThreshold
                      ? Colors.orangeAccent
                      : Colors.white70,
                ),
              ),
            if (metrics.captureMs > 0 || metrics.blurRetryCount > 0)
              Text(
                'Capture: ${metrics.captureMs}ms | retries=${metrics.blurRetryCount}',
              ),
            if (metrics.afLockApplied != null ||
                metrics.aeLockApplied != null ||
                metrics.focusMs > 0)
              Text(
                'AF/AE: focus ${metrics.focusMs}ms | '
                'afLock=${_lockStatusLabel(metrics.afLockApplied)} | '
                'aeLock=${_lockStatusLabel(metrics.aeLockApplied)}',
              ),
            if (metrics.autoCropStrategy != null ||
                metrics.autoCropFallbackReason != null)
              Text(_buildCropDiagnosticLine(metrics)),
            if (metrics.topCandidateContours.isNotEmpty)
              Text(
                'Top3Contours: ${metrics.topCandidateContours.join(" | ")}',
                maxLines: 2,
                overflow: TextOverflow.ellipsis,
              ),
            if (metrics.blMeanLuma != null ||
                metrics.brMeanLuma != null ||
                metrics.roiMeanLuma != null)
              Text(_buildLumaDiagnosticLine(metrics)),
            if (metrics.ocrPassSequence.isNotEmpty)
              Text(
                'Passes(${metrics.ocrPassSequence.length}): '
                '${metrics.ocrPassSequence.join("; ")} '
                '| #=${metrics.collectorNumberPass ?? "none"}',
                maxLines: 2,
                overflow: TextOverflow.ellipsis,
              ),
            const SizedBox(height: 4),
            Wrap(
              spacing: 8,
              runSpacing: 4,
              crossAxisAlignment: WrapCrossAlignment.center,
              children: [
                FilterChip(
                  label: const Text(
                    'Force PaddleOCR',
                    style: TextStyle(fontSize: 10, fontWeight: FontWeight.w600),
                  ),
                  selected: forcePaddleForBottom,
                  onSelected: onToggleForcePaddle == null
                      ? null
                      : (_) => onToggleForcePaddle!(),
                  visualDensity: VisualDensity.compact,
                  materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
                  padding: const EdgeInsets.symmetric(horizontal: 4),
                  backgroundColor: Colors.white10,
                  selectedColor: Colors.cyanAccent.withValues(alpha: 0.25),
                  checkmarkColor: Colors.cyanAccent,
                  labelStyle: TextStyle(
                    color: forcePaddleForBottom
                        ? Colors.cyanAccent
                        : Colors.white70,
                  ),
                  side: BorderSide(
                    color: forcePaddleForBottom
                        ? Colors.cyanAccent
                        : Colors.white24,
                  ),
                ),
                Text(
                  'paddleMs: ${metrics.paddleOcrMs}ms',
                  style: const TextStyle(
                    color: Colors.cyanAccent,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ],
            ),
            Text(
              'Parsed: name=${metrics.parsedName ?? "?"} | '
              'src=${metrics.parsedNameSource ?? "-"} | '
              '#=${metrics.parsedNumber ?? "?"} | '
              'set=${metrics.parsedSetCode ?? "-"} | '
              'reg=${metrics.parsedRegulationMark ?? "-"} | '
              'HP=${metrics.parsedHp?.toString() ?? "?"}'
              '${metrics.parserRepairs.isNotEmpty ? " | repairs=${metrics.parserRepairs.join(";")}" : ""}',
              maxLines: 3,
              overflow: TextOverflow.ellipsis,
            ),
            if (metrics.detectedBarcodes.isNotEmpty)
              Text('Barcode: ${metrics.detectedBarcodes.join(", ")}'),
            if (roiSummary.isNotEmpty) ...[
              const SizedBox(height: 4),
              Text(roiSummary, maxLines: 5, overflow: TextOverflow.ellipsis),
            ],
            if (savedDebugRoisPath != null) ...[
              const SizedBox(height: 4),
              Text(
                'Saved ROIs: $savedDebugRoisPath',
                style: const TextStyle(color: Colors.cyanAccent),
                maxLines: 2,
                overflow: TextOverflow.ellipsis,
              ),
            ],
          ],
        ),
      ),
    );
  }

  static String _lockStatusLabel(bool? applied) {
    if (applied == null) {
      return '-';
    }
    return applied ? 'ON' : 'OFF';
  }

  static String _buildPrepBreakdownSuffix(ScannerDebugMetrics metrics) {
    if (metrics.prepDecodeMs == null &&
        metrics.prepCropMs == null &&
        metrics.prepRoiMs == null) {
      return '';
    }
    return ' (dec:${metrics.prepDecodeMs ?? 0}/crop:${metrics.prepCropMs ?? 0}/roi:${metrics.prepRoiMs ?? 0})';
  }

  static String _buildRoiSharpnessSuffix(ScannerDebugMetrics metrics) {
    final parts = <String>[];
    if (metrics.topStripSharpness != null) {
      parts.add('Top:${metrics.topStripSharpness!.toStringAsFixed(1)}');
    }
    if (metrics.bottomStripSharpness != null) {
      parts.add('Bot:${metrics.bottomStripSharpness!.toStringAsFixed(1)}');
    }
    return parts.isEmpty ? '' : ' (${parts.join(" ")})';
  }

  static String _buildCropDiagnosticLine(ScannerDebugMetrics metrics) {
    final head = metrics.cardAutoCropped
        ? 'AUTO(${metrics.autoCropStrategy ?? "canny"})'
        : 'FALLBACK(${metrics.autoCropFallbackReason ?? "?"})';
    final parts = <String>[head];
    if (metrics.autoCropAreaFraction != null) {
      parts.add('area=${metrics.autoCropAreaFraction!.toStringAsFixed(2)}');
    }
    if (metrics.autoCropAspectRatio != null) {
      parts.add('ar=${metrics.autoCropAspectRatio!.toStringAsFixed(2)}');
    }
    if (metrics.warpMinEdgeRatio != null) {
      parts.add('edge=${metrics.warpMinEdgeRatio!.toStringAsFixed(2)}');
    }
    if (metrics.warpMinCornerAngleDeg != null &&
        metrics.warpMaxCornerAngleDeg != null) {
      parts.add(
        'ang=${metrics.warpMinCornerAngleDeg!.round()}-${metrics.warpMaxCornerAngleDeg!.round()}',
      );
    }
    return 'Crop: ${parts.join(" | ")}';
  }

  static String _buildLumaDiagnosticLine(ScannerDebugMetrics metrics) {
    String fmt(double? luma, bool? isDark) {
      if (luma == null) {
        return '-';
      }
      final tag = isDark == null ? '' : (isDark ? '(DARK)' : '(LIGHT)');
      return '${luma.toStringAsFixed(0)}$tag';
    }

    if (metrics.blMeanLuma != null || metrics.brMeanLuma != null) {
      return 'Luma(thr=${kDarkCornerLuminanceThreshold.toInt()}/${kDarkRoiMeanLuminanceThreshold.toInt()}): '
          'BL=${fmt(metrics.blMeanLuma, metrics.blIsDark)} '
          'BR=${fmt(metrics.brMeanLuma, metrics.brIsDark)} '
          'Strip=${fmt(metrics.roiMeanLuma, metrics.roiIsDark)}';
    }
    return 'Luma(thr=${kDarkRoiMeanLuminanceThreshold.toInt()}): '
        'Slab=${fmt(metrics.roiMeanLuma, metrics.roiIsDark)}';
  }
}
