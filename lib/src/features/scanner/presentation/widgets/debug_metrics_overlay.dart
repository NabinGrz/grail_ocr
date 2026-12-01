import 'package:flutter/material.dart';

import '../../domain/entities/scanner_debug_metrics.dart';

class DebugMetricsOverlay extends StatelessWidget {
  const DebugMetricsOverlay({
    super.key,
    required this.metrics,
    required this.consensusReason,
    required this.onSaveDebugRois,
    this.hasDebugSnapshots = true,
    this.savedDebugRoisPath,
  });

  final ScannerDebugMetrics metrics;
  final String consensusReason;
  final VoidCallback onSaveDebugRois;
  final bool hasDebugSnapshots;
  final String? savedDebugRoisPath;

  @override
  Widget build(BuildContext context) {
    final roiSummary = metrics.roiOcrTexts.entries
        .map((e) => '${e.key}: "${e.value.replaceAll('\n', ' ').trim()}"')
        .join('\n');

    final voteSummary = metrics.fieldVotes
        .map((v) => '${v.label}: ${v.bestValue ?? "?"} (${v.votes}/${v.windowSize})')
        .join(' | ');

    final gateLabel = metrics.rejectedByBlurGate
        ? 'REJECTED: BLUR'
        : metrics.rejectedByGlareGate
            ? 'REJECTED: GLARE'
            : 'OK';

    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(10),
      decoration: BoxDecoration(
        color: Colors.black.withValues(alpha: 0.80),
        borderRadius: BorderRadius.circular(10),
        border: Border.all(
          color: (metrics.rejectedByBlurGate || metrics.rejectedByGlareGate)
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
                    '[$gateLabel] Sharp: ${metrics.sharpnessScore.toStringAsFixed(1)} | '
                    'Glare: ${(metrics.glareRatio * 100).toStringAsFixed(1)}%',
                    style: TextStyle(
                      color: (metrics.rejectedByBlurGate ||
                              metrics.rejectedByGlareGate)
                          ? Colors.orangeAccent
                          : Colors.greenAccent,
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                ),
                TextButton.icon(
                  onPressed: onSaveDebugRois,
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
              ],
            ),
            Text(
              'Timing: prep ${metrics.prepMs}ms | ocr ${metrics.ocrMs}ms '
              '(${metrics.ocrPasses}p) | total ${metrics.latencyMs}ms',
            ),
            Text(
              'Parsed: name=${metrics.parsedName ?? "?"} | #=${metrics.parsedNumber ?? "?"}',
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
            ),
            if (metrics.activeBottomPass != null)
              Text('Bottom pass: ${metrics.activeBottomPass}'),
            if (voteSummary.isNotEmpty) Text('Votes: $voteSummary'),
            if (consensusReason.isNotEmpty) Text('Status: $consensusReason'),
            if (metrics.detectedBarcodes.isNotEmpty)
              Text('Barcode: ${metrics.detectedBarcodes.join(", ")}'),
            if (roiSummary.isNotEmpty) ...[
              const SizedBox(height: 4),
              Text(
                roiSummary,
                maxLines: 5,
                overflow: TextOverflow.ellipsis,
              ),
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
}
