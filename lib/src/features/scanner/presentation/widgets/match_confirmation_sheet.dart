import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:path/path.dart' as p;

import '../../domain/entities/extracted_card_data.dart';
import '../../domain/entities/scan_mode.dart';

class MatchConfirmationSheet extends StatefulWidget {
  const MatchConfirmationSheet({
    super.key,
    required this.data,
    required this.selectedFinish,
    required this.onSelectFinish,
    required this.onScanNext,
  });

  final ExtractedCardData data;
  final CardFinish selectedFinish;
  final ValueChanged<CardFinish> onSelectFinish;
  final VoidCallback onScanNext;

  @override
  State<MatchConfirmationSheet> createState() => _MatchConfirmationSheetState();
}

class _MatchConfirmationSheetState extends State<MatchConfirmationSheet> {
  bool _showJsonPreview = false;

  @override
  Widget build(BuildContext context) {
    final data = widget.data;
    final fields = data.extracted;
    final graded = data.graded;
    final metrics = data.captureMetrics;

    final cardName = fields.cardName.value ?? 'Unknown Card';
    final collector = fields.collectorNumber.value ?? '—';
    final setCode = fields.setCode.value;
    final regMark = fields.regulationMark.value;
    final hp = fields.hp.value;
    final jpegName = data.croppedCardJpegPath != null
        ? p.basename(data.croppedCardJpegPath!)
        : 'none';

    return Container(
      width: double.infinity,
      padding: const EdgeInsets.fromLTRB(16, 14, 16, 20),
      decoration: const BoxDecoration(
        color: Color(0xFF14171C),
        borderRadius: BorderRadius.vertical(top: Radius.circular(20)),
        boxShadow: [
          BoxShadow(
            color: Colors.black54,
            blurRadius: 16,
            offset: Offset(0, -4),
          ),
        ],
      ),
      child: SafeArea(
        top: false,
        child: SingleChildScrollView(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: [
              Row(
                children: [
                  Expanded(
                    child: Text(
                      cardName,
                      style: const TextStyle(
                        color: Colors.white,
                        fontSize: 18,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ),
                  _VoteBadge(
                    label: 'Name',
                    votes: fields.cardName.votes,
                  ),
                  const SizedBox(width: 6),
                  _VoteBadge(
                    label: '#',
                    votes: fields.collectorNumber.votes,
                  ),
                ],
              ),
              const SizedBox(height: 8),
              Wrap(
                spacing: 8,
                runSpacing: 6,
                children: [
                  _FieldChip(
                    label: 'Collector #',
                    value: collector,
                    votes: fields.collectorNumber.votes,
                  ),
                  if (setCode != null)
                    _FieldChip(
                      label: 'Set',
                      value: setCode,
                      votes: fields.setCode.votes,
                    ),
                  if (regMark != null)
                    _FieldChip(
                      label: 'Reg',
                      value: regMark,
                      votes: fields.regulationMark.votes,
                    ),
                  if (hp != null)
                    _FieldChip(
                      label: 'HP',
                      value: '$hp',
                      votes: fields.hp.votes,
                    ),
                ],
              ),
              if (data.mode == ScanMode.graded && graded != null) ...[
                const SizedBox(height: 10),
                Container(
                  width: double.infinity,
                  padding: const EdgeInsets.symmetric(
                    horizontal: 12,
                    vertical: 8,
                  ),
                  decoration: BoxDecoration(
                    color: Colors.cyanAccent.withValues(alpha: 0.12),
                    borderRadius: BorderRadius.circular(10),
                    border: Border.all(
                      color: Colors.cyanAccent.withValues(alpha: 0.35),
                    ),
                  ),
                  child: Text(
                    'Grader: ${graded.grader.value ?? "?"} (${graded.grader.votes}/5)  •  '
                    'Grade: ${graded.grade.value ?? "?"} (${graded.grade.votes}/5)  •  '
                    'Cert: ${graded.certNumber.value ?? "N/A"} [${graded.certFromBarcode ? "barcode" : "ocr"}]',
                    style: const TextStyle(
                      color: Colors.cyanAccent,
                      fontSize: 12,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ),
              ],
              const SizedBox(height: 8),
              Text(
                'Frames: ${metrics.framesEvaluated} • Sharpness: ${metrics.sharpnessScore.toStringAsFixed(1)} • '
                'Glare: ${(metrics.glareRatio * 100).toStringAsFixed(1)}% • JPEG: $jpegName',
                style: const TextStyle(
                  color: Colors.white60,
                  fontSize: 11,
                ),
              ),
              const SizedBox(height: 10),
              const Text(
                'Finish',
                style: TextStyle(
                  color: Colors.white70,
                  fontSize: 12,
                  fontWeight: FontWeight.w600,
                ),
              ),
              const SizedBox(height: 6),
              Wrap(
                spacing: 8,
                runSpacing: 6,
                children: CardFinish.values.map((finish) {
                  final selected = finish == widget.selectedFinish;
                  return ChoiceChip(
                    label: Text(finish.label),
                    selected: selected,
                    selectedColor: Colors.amberAccent,
                    backgroundColor: const Color(0xFF222730),
                    labelStyle: TextStyle(
                      color: selected ? Colors.black : Colors.white,
                      fontSize: 12,
                      fontWeight: FontWeight.w600,
                    ),
                    onSelected: (_) => widget.onSelectFinish(finish),
                  );
                }).toList(growable: false),
              ),
              const SizedBox(height: 8),
              TextButton.icon(
                onPressed: () {
                  setState(() {
                    _showJsonPreview = !_showJsonPreview;
                  });
                },
                icon: Icon(
                  _showJsonPreview ? Icons.code_off : Icons.data_object,
                  size: 16,
                ),
                label: Text(_showJsonPreview ? 'Hide JSON' : 'Preview JSON'),
              ),
              if (_showJsonPreview)
                Container(
                  width: double.infinity,
                  constraints: const BoxConstraints(maxHeight: 160),
                  padding: const EdgeInsets.all(8),
                  decoration: BoxDecoration(
                    color: Colors.black54,
                    borderRadius: BorderRadius.circular(8),
                    border: Border.all(color: Colors.white12),
                  ),
                  child: SingleChildScrollView(
                    child: SelectableText(
                      const JsonEncoder.withIndent('  ').convert(data.toJson()),
                      style: const TextStyle(
                        color: Colors.greenAccent,
                        fontSize: 10,
                        fontFamily: 'monospace',
                      ),
                    ),
                  ),
                ),
              const SizedBox(height: 10),
              SizedBox(
                width: double.infinity,
                child: FilledButton.icon(
                  onPressed: widget.onScanNext,
                  icon: const Icon(Icons.qr_code_scanner),
                  label: const Text('Scan Next Card'),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _VoteBadge extends StatelessWidget {
  const _VoteBadge({
    required this.label,
    required this.votes,
  });

  final String label;
  final int votes;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
      decoration: BoxDecoration(
        color: Colors.greenAccent.withValues(alpha: 0.16),
        borderRadius: BorderRadius.circular(10),
      ),
      child: Text(
        '$label $votes/5',
        style: const TextStyle(
          color: Colors.greenAccent,
          fontSize: 11,
          fontWeight: FontWeight.w700,
        ),
      ),
    );
  }
}

class _FieldChip extends StatelessWidget {
  const _FieldChip({
    required this.label,
    required this.value,
    required this.votes,
  });

  final String label;
  final String value;
  final int votes;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
      decoration: BoxDecoration(
        color: const Color(0xFF222730),
        borderRadius: BorderRadius.circular(8),
        border: Border.all(color: Colors.white12),
      ),
      child: Text(
        '$label: $value ($votes/5)',
        style: const TextStyle(
          color: Colors.white,
          fontSize: 12,
          fontWeight: FontWeight.w500,
        ),
      ),
    );
  }
}
