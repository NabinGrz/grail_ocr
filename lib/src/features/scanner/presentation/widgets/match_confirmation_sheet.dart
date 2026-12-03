import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:path/path.dart' as p;

import '../../domain/entities/extracted_card_data.dart';
import '../../domain/entities/scan_mode.dart';

class MatchConfirmationSheet extends StatefulWidget {
  const MatchConfirmationSheet({
    super.key,
    required this.data,
    required this.selectedFinish,
    required this.onSelectFinish,
    required this.onRetake,
    required this.onConfirm,
  });

  final ExtractedCardData data;
  final CardFinish selectedFinish;
  final ValueChanged<CardFinish> onSelectFinish;
  final VoidCallback onRetake;
  final ValueChanged<ExtractedCardData> onConfirm;

  @override
  State<MatchConfirmationSheet> createState() => _MatchConfirmationSheetState();
}

class _MatchConfirmationSheetState extends State<MatchConfirmationSheet> {
  bool _showJsonPreview = false;

  late TextEditingController _cardNameCtrl;
  late TextEditingController _collectorCtrl;
  late TextEditingController _setCodeCtrl;
  late TextEditingController _regMarkCtrl;
  late TextEditingController _hpCtrl;
  late TextEditingController _graderCtrl;
  late TextEditingController _gradeCtrl;
  late TextEditingController _certCtrl;

  @override
  void initState() {
    super.initState();
    _initControllers(widget.data);
  }

  @override
  void didUpdateWidget(covariant MatchConfirmationSheet oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!identical(widget.data, oldWidget.data)) {
      _disposeControllers();
      _initControllers(widget.data);
    }
  }

  @override
  void dispose() {
    _disposeControllers();
    super.dispose();
  }

  void _initControllers(ExtractedCardData data) {
    _cardNameCtrl = TextEditingController(
      text: data.extracted.cardName.value ?? '',
    );
    _collectorCtrl = TextEditingController(
      text: data.extracted.collectorNumber.value ?? '',
    );
    _setCodeCtrl = TextEditingController(
      text: data.extracted.setCode.value ?? '',
    );
    _regMarkCtrl = TextEditingController(
      text: data.extracted.regulationMark.value ?? '',
    );
    _hpCtrl = TextEditingController(
      text: data.extracted.hp.value?.toString() ?? '',
    );
    _graderCtrl = TextEditingController(
      text: data.graded?.grader.value ?? '',
    );
    _gradeCtrl = TextEditingController(
      text: data.graded?.grade.value ?? '',
    );
    _certCtrl = TextEditingController(
      text: data.graded?.certNumber.value ?? '',
    );
  }

  void _disposeControllers() {
    _cardNameCtrl.dispose();
    _collectorCtrl.dispose();
    _setCodeCtrl.dispose();
    _regMarkCtrl.dispose();
    _hpCtrl.dispose();
    _graderCtrl.dispose();
    _gradeCtrl.dispose();
    _certCtrl.dispose();
  }

  ExtractedField<String> _mergeStringField(
    ExtractedField<String> original,
    String text, {
    bool uppercase = false,
  }) {
    final trimmed = text.trim();
    final normalized = uppercase ? trimmed.toUpperCase() : trimmed;
    final originalText = (original.value ?? '').trim();
    final changed = normalized != originalText;
    if (normalized.isEmpty) {
      return ExtractedField<String>(
        value: null,
        source: changed ? 'manual_edit' : original.source,
        alternates: original.alternates,
      );
    }
    return ExtractedField<String>(
      value: normalized,
      source: changed ? 'manual_edit' : (original.source ?? 'manual_edit'),
      alternates: original.alternates,
    );
  }

  ExtractedField<int> _mergeIntField(
    ExtractedField<int> original,
    String text,
  ) {
    final trimmed = text.trim();
    final parsed = int.tryParse(trimmed);
    final originalText = original.value?.toString() ?? '';
    final changed = trimmed != originalText;
    return ExtractedField<int>(
      value: parsed,
      source: changed ? 'manual_edit' : (parsed != null ? original.source : null),
      alternates: original.alternates,
    );
  }

  ExtractedCardData _buildCurrentData() {
    final base = widget.data;
    final orig = base.extracted;

    final updatedExtracted = orig.copyWith(
      cardName: _mergeStringField(orig.cardName, _cardNameCtrl.text),
      collectorNumber: _mergeStringField(
        orig.collectorNumber,
        _collectorCtrl.text,
        uppercase: true,
      ),
      setCode: _mergeStringField(
        orig.setCode,
        _setCodeCtrl.text,
        uppercase: true,
      ),
      regulationMark: _mergeStringField(
        orig.regulationMark,
        _regMarkCtrl.text,
        uppercase: true,
      ),
      hp: _mergeIntField(orig.hp, _hpCtrl.text),
    );

    GradedExtractionData? updatedGraded;
    var certEdited = false;
    if (base.mode == ScanMode.graded) {
      final origGraded = base.graded ?? const GradedExtractionData();
      final certField = _mergeStringField(
        origGraded.certNumber,
        _certCtrl.text,
        uppercase: true,
      );
      certEdited = certField.source == 'manual_edit';
      updatedGraded = origGraded.copyWith(
        grader: _mergeStringField(
          origGraded.grader,
          _graderCtrl.text,
          uppercase: true,
        ),
        grade: _mergeStringField(
          origGraded.grade,
          _gradeCtrl.text,
          uppercase: true,
        ),
        certNumber: certField,
        certFromBarcode: certEdited ? false : origGraded.certFromBarcode,
      );
    }

    final draft = base.copyWith(
      extracted: updatedExtracted,
      graded: updatedGraded,
    );
    final anyManualEdit = updatedExtracted.cardName.source == 'manual_edit' ||
        updatedExtracted.collectorNumber.source == 'manual_edit' ||
        updatedExtracted.setCode.source == 'manual_edit' ||
        updatedExtracted.regulationMark.source == 'manual_edit' ||
        updatedExtracted.hp.source == 'manual_edit' ||
        (updatedGraded?.grader.source == 'manual_edit') ||
        (updatedGraded?.grade.source == 'manual_edit') ||
        certEdited;

    final ready = draft.hasRequiredFields &&
        (anyManualEdit ||
            (!base.captureMetrics.isBlurry && !base.captureMetrics.hasGlare));
    return draft.copyWith(readyForValidation: ready);
  }

  String? _buildWarningMessage(ExtractedCardData current) {
    final metrics = current.captureMetrics;
    final issues = <String>[];
    if (metrics.isBlurry) {
      if (metrics.blurRetryCount > 0) {
        final attempts = metrics.blurRetryCount + 1;
        issues.add(
          'Blur detected (best of $attempts) - hold steady or tap card to focus',
        );
      } else {
        issues.add('Blur detected');
      }
    }
    if (metrics.hasGlare) {
      issues.add('Glare detected - tilt the card slightly to avoid reflections');
    }
    if (!current.hasRequiredFields) {
      issues.add('Required fields incomplete');
    }
    if (issues.isEmpty) {
      return null;
    }
    return '${issues.join(' / ')} — edit below or tap Retake';
  }

  @override
  Widget build(BuildContext context) {
    final currentData = _buildCurrentData();
    final metrics = currentData.captureMetrics;
    final warningMessage = _buildWarningMessage(currentData);
    final jpegName = currentData.croppedCardJpegPath != null
        ? p.basename(currentData.croppedCardJpegPath!)
        : 'none';

    return Container(
      width: double.infinity,
      constraints: BoxConstraints(
        maxHeight: MediaQuery.sizeOf(context).height * 0.78,
      ),
      padding: const EdgeInsets.fromLTRB(16, 14, 16, 18),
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
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Flexible(
              child: SingleChildScrollView(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  mainAxisSize: MainAxisSize.min,
                  children: [
              Row(
                children: [
                  Expanded(
                    child: Text(
                      currentData.extracted.cardName.value ?? 'Extracted Card',
                      style: const TextStyle(
                        color: Colors.white,
                        fontSize: 18,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ),
                  _SourceBadge(
                    label: currentData.mode == ScanMode.graded
                        ? (currentData.graded?.certNumber.source ?? 'ocr')
                        : (currentData.extracted.collectorNumber.source ??
                            'ocr'),
                  ),
                ],
              ),
              if (warningMessage != null) ...[
                const SizedBox(height: 10),
                Container(
                  width: double.infinity,
                  padding: const EdgeInsets.symmetric(
                    horizontal: 12,
                    vertical: 8,
                  ),
                  decoration: BoxDecoration(
                    color: Colors.amber.shade900.withValues(alpha: 0.35),
                    borderRadius: BorderRadius.circular(10),
                    border: Border.all(
                      color: Colors.amberAccent.withValues(alpha: 0.7),
                    ),
                  ),
                  child: Row(
                    children: [
                      const Icon(
                        Icons.warning_amber_rounded,
                        color: Colors.amberAccent,
                        size: 18,
                      ),
                      const SizedBox(width: 8),
                      Expanded(
                        child: Text(
                          warningMessage,
                          style: const TextStyle(
                            color: Colors.amberAccent,
                            fontSize: 12,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ],
              const SizedBox(height: 10),
              if (currentData.mode == ScanMode.graded) ...[
                Row(
                  children: [
                    Expanded(
                      child: _EditableField(
                        controller: _graderCtrl,
                        label: 'Grader',
                        source: currentData.graded?.grader.source,
                        onChanged: (_) => setState(() {}),
                      ),
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: _EditableField(
                        controller: _gradeCtrl,
                        label: 'Grade',
                        source: currentData.graded?.grade.source,
                        onChanged: (_) => setState(() {}),
                      ),
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      flex: 2,
                      child: _EditableField(
                        controller: _certCtrl,
                        label: 'Cert #',
                        source: currentData.graded?.certNumber.source,
                        onChanged: (_) => setState(() {}),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 8),
              ],
              _EditableField(
                controller: _cardNameCtrl,
                label: 'Card Name',
                source: currentData.extracted.cardName.source,
                onChanged: (_) => setState(() {}),
              ),
              const SizedBox(height: 8),
              Row(
                children: [
                  Expanded(
                    flex: 2,
                    child: _EditableField(
                      controller: _collectorCtrl,
                      label: 'Collector #',
                      source: currentData.extracted.collectorNumber.source,
                      onChanged: (_) => setState(() {}),
                    ),
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: _EditableField(
                      controller: _setCodeCtrl,
                      label: 'Set',
                      source: currentData.extracted.setCode.source,
                      onChanged: (_) => setState(() {}),
                    ),
                  ),
                  if (currentData.mode == ScanMode.raw) ...[
                    const SizedBox(width: 8),
                    Expanded(
                      child: _EditableField(
                        controller: _regMarkCtrl,
                        label: 'Reg',
                        source: currentData.extracted.regulationMark.source,
                        onChanged: (_) => setState(() {}),
                      ),
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: _EditableField(
                        controller: _hpCtrl,
                        label: 'HP',
                        keyboardType: TextInputType.number,
                        inputFormatters: [
                          FilteringTextInputFormatter.digitsOnly,
                        ],
                        source: currentData.extracted.hp.source,
                        onChanged: (_) => setState(() {}),
                      ),
                    ),
                  ],
                ],
              ),
              const SizedBox(height: 8),
              Text(
                'Sharpness: ${metrics.sharpnessScore.toStringAsFixed(1)} • '
                'Glare: ${(metrics.glareRatio * 100).toStringAsFixed(1)}% • '
                '${metrics.totalMs}ms (${metrics.ocrPassesUsed}p) • JPEG: $jpegName',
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
              const SizedBox(height: 6),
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
                      const JsonEncoder.withIndent('  ')
                          .convert(currentData.toJson()),
                      style: const TextStyle(
                        color: Colors.greenAccent,
                        fontSize: 10,
                        fontFamily: 'monospace',
                      ),
                    ),
                  ),
                ),
            ],
          ),
        ),
            ),
            const SizedBox(height: 10),
            Row(
              children: [
                Expanded(
                  child: OutlinedButton.icon(
                    onPressed: widget.onRetake,
                    style: OutlinedButton.styleFrom(
                      foregroundColor: Colors.white,
                      side: const BorderSide(color: Colors.white30),
                    ),
                    icon: const Icon(Icons.refresh),
                    label: const Text('Retake'),
                  ),
                ),
                const SizedBox(width: 12),
                Expanded(
                  flex: 2,
                  child: FilledButton.icon(
                    onPressed: () => widget.onConfirm(currentData),
                    icon: const Icon(Icons.check),
                    label: const Text('Confirm'),
                  ),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }
}

class _SourceBadge extends StatelessWidget {
  const _SourceBadge({required this.label});

  final String label;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
      decoration: BoxDecoration(
        color: Colors.greenAccent.withValues(alpha: 0.16),
        borderRadius: BorderRadius.circular(10),
      ),
      child: Text(
        label,
        style: const TextStyle(
          color: Colors.greenAccent,
          fontSize: 11,
          fontWeight: FontWeight.w700,
        ),
      ),
    );
  }
}

class _EditableField extends StatelessWidget {
  const _EditableField({
    required this.controller,
    required this.label,
    required this.onChanged,
    this.source,
    this.keyboardType,
    this.inputFormatters,
  });

  final TextEditingController controller;
  final String label;
  final String? source;
  final ValueChanged<String> onChanged;
  final TextInputType? keyboardType;
  final List<TextInputFormatter>? inputFormatters;

  @override
  Widget build(BuildContext context) {
    final isManual = source == 'manual_edit';
    final isPaddle = source == 'paddle_onnx';
    final isInferred =
        source == 'rule_inferred' ||
        source == 'inferred_reg_mark_g' ||
        source == 'inferred';
    final badgeLabel = isPaddle ? 'Local AI' : (isInferred ? 'inferred' : null);
    final badgeColor = isPaddle ? Colors.cyanAccent : Colors.orangeAccent;

    return TextFormField(
      controller: controller,
      keyboardType: keyboardType,
      inputFormatters: inputFormatters,
      style: const TextStyle(
        color: Colors.white,
        fontSize: 13,
        fontWeight: FontWeight.w600,
      ),
      decoration: InputDecoration(
        label: badgeLabel != null
            ? Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Flexible(
                    child: Text(
                      label,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        color: badgeColor,
                        fontSize: 11,
                      ),
                    ),
                  ),
                  const SizedBox(width: 4),
                  _FieldSourceBadge(text: badgeLabel, color: badgeColor),
                ],
              )
            : Text(
                isManual ? '$label (edited)' : label,
                style: TextStyle(
                  color: isManual ? Colors.amberAccent : Colors.white60,
                  fontSize: 11,
                ),
              ),
        isDense: true,
        filled: true,
        fillColor: const Color(0xFF222730),
        contentPadding: const EdgeInsets.symmetric(horizontal: 10, vertical: 9),
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(8),
          borderSide: const BorderSide(color: Colors.white12),
        ),
        enabledBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(8),
          borderSide: BorderSide(
            color: isManual
                ? Colors.amberAccent.withValues(alpha: 0.6)
                : badgeLabel != null
                    ? badgeColor.withValues(alpha: 0.5)
                    : Colors.white12,
          ),
        ),
        focusedBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(8),
          borderSide: const BorderSide(color: Colors.amberAccent),
        ),
      ),
      onChanged: onChanged,
    );
  }
}

class _FieldSourceBadge extends StatelessWidget {
  const _FieldSourceBadge({
    required this.text,
    required this.color,
  });

  final String text;
  final Color color;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 5, vertical: 1),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.16),
        borderRadius: BorderRadius.circular(6),
        border: Border.all(
          color: color.withValues(alpha: 0.5),
          width: 0.7,
        ),
      ),
      child: Text(
        text,
        style: TextStyle(
          color: color,
          fontSize: 9,
          fontWeight: FontWeight.w700,
        ),
      ),
    );
  }
}
