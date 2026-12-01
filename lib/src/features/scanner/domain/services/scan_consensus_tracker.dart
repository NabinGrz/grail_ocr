import 'dart:typed_data';

import '../entities/extracted_card_data.dart';
import '../entities/scan_mode.dart';
import '../entities/scanner_debug_metrics.dart';
import '../parsers/collector_number_parser.dart';
import 'card_scan_pipeline.dart';

class ConsensusDecision {
  const ConsensusDecision({
    required this.isLocked,
    required this.extractedData,
    required this.fieldVotes,
    this.sharpestCroppedCardJpegBytes,
    this.reason = '',
  });

  final bool isLocked;
  final ExtractedCardData extractedData;
  final List<FieldVoteProgress> fieldVotes;
  final Uint8List? sharpestCroppedCardJpegBytes;
  final String reason;
}

/// Rolling 5-frame field-level voter that stabilizes extracted OCR fields and
/// retains the sharpest cropped card JPEG for downstream validation.
class ScanConsensusTracker {
  ScanConsensusTracker({
    this.windowSize = 5,
    this.requiredMajorityVotes = 3,
  });

  final int windowSize;
  final int requiredMajorityVotes;

  final List<FrameExtractionResult> _history = [];
  int _framesEvaluated = 0;
  double _bestSharpness = -1.0;
  double _bestGlareRatio = 0.0;
  Uint8List? _sharpestJpegBytes;

  List<FrameExtractionResult> get history => List.unmodifiable(_history);

  void reset() {
    _history.clear();
    _framesEvaluated = 0;
    _bestSharpness = -1.0;
    _bestGlareRatio = 0.0;
    _sharpestJpegBytes = null;
  }

  ConsensusDecision recordFrame(FrameExtractionResult frame) {
    _framesEvaluated++;
    _history.add(frame);
    if (_history.length > windowSize) {
      _history.removeAt(0);
    }

    if (frame.croppedCardJpegBytes != null &&
        frame.sharpnessScore > _bestSharpness) {
      _bestSharpness = frame.sharpnessScore;
      _bestGlareRatio = frame.glareRatio;
      _sharpestJpegBytes = frame.croppedCardJpegBytes;
    }

    final cardNameVote = _voteString(
      _history.map((f) => f.cardName).toList(growable: false),
      caseInsensitive: true,
    );
    final collectorVote = _voteCollectorNumber(
      _history.map((f) => f.collectorNumber).toList(growable: false),
    );
    final setCodeVote = _voteString(
      _history.map((f) => f.setCode).toList(growable: false),
      uppercase: true,
    );
    final regMarkVote = _voteString(
      _history.map((f) => f.regulationMark).toList(growable: false),
      uppercase: true,
    );
    final hpVote = _voteInt(
      _history.map((f) => f.hp).toList(growable: false),
    );

    GradedExtractionData? gradedData;
    var graderStabilized = false;
    var gradeStabilized = false;
    var certFromBarcode = false;
    var certOcrVotes = 0;

    if (frame.mode == ScanMode.graded) {
      final graderVote = _voteString(
        _history.map((f) => f.grader).toList(growable: false),
        uppercase: true,
      );
      final gradeVote = _voteString(
        _history.map((f) => f.grade).toList(growable: false),
        uppercase: true,
      );

      final barcodeCerts = _history
          .where((f) => f.certFromBarcode && f.certNumber != null)
          .map((f) => f.certNumber!)
          .toList(growable: false);
      certFromBarcode = barcodeCerts.isNotEmpty;

      final certVote = certFromBarcode
          ? _voteString(barcodeCerts, uppercase: true)
          : _voteString(
              _history.map((f) => f.certNumber).toList(growable: false),
              uppercase: true,
            );
      certOcrVotes = certVote.field.votes;

      final releaseYearVote = _voteInt(
        _history.map((f) => f.releaseYear).toList(growable: false),
      );
      final setLineVote = _voteString(
        _history.map((f) => f.setLine).toList(growable: false),
        caseInsensitive: true,
      );

      graderStabilized = graderVote.isStabilized;
      gradeStabilized = gradeVote.isStabilized;

      gradedData = GradedExtractionData(
        grader: graderVote.field,
        grade: gradeVote.field,
        certNumber: certVote.field,
        certFromBarcode: certFromBarcode,
        releaseYear: releaseYearVote.field.value,
        setLine: setLineVote.field.value,
      );
    }

    final isLocked = frame.mode == ScanMode.raw
        ? (cardNameVote.isStabilized && collectorVote.isStabilized)
        : (graderStabilized &&
            gradeStabilized &&
            (certFromBarcode ||
                certOcrVotes >= requiredMajorityVotes ||
                cardNameVote.field.votes >= requiredMajorityVotes));

    final metrics = CaptureMetrics(
      framesEvaluated: _framesEvaluated,
      sharpnessScore: _bestSharpness >= 0 ? _bestSharpness : frame.sharpnessScore,
      glareRatio: _bestSharpness >= 0 ? _bestGlareRatio : frame.glareRatio,
    );

    final extracted = ExtractedCardData(
      mode: frame.mode,
      readyForValidation: isLocked,
      captureMetrics: metrics,
      extracted: ExtractedFieldsPayload(
        cardName: cardNameVote.field,
        collectorNumber: collectorVote.field,
        setCode: setCodeVote.field,
        regulationMark: regMarkVote.field,
        hp: hpVote.field,
      ),
      graded: gradedData,
      rawLines: _collectUniqueRawLines(),
    );

    final fieldVotes = <FieldVoteProgress>[
      FieldVoteProgress(
        label: 'Name',
        bestValue: cardNameVote.field.value,
        votes: cardNameVote.field.votes,
        windowSize: _history.length,
      ),
      FieldVoteProgress(
        label: '#',
        bestValue: collectorVote.field.value,
        votes: collectorVote.field.votes,
        windowSize: _history.length,
      ),
      if (frame.mode == ScanMode.raw) ...[
        FieldVoteProgress(
          label: 'HP',
          bestValue: hpVote.field.value?.toString(),
          votes: hpVote.field.votes,
          windowSize: _history.length,
        ),
        FieldVoteProgress(
          label: 'Set',
          bestValue: setCodeVote.field.value,
          votes: setCodeVote.field.votes,
          windowSize: _history.length,
        ),
      ] else if (gradedData != null) ...[
        FieldVoteProgress(
          label: 'Grader',
          bestValue: gradedData.grader.value,
          votes: gradedData.grader.votes,
          windowSize: _history.length,
        ),
        FieldVoteProgress(
          label: 'Grade',
          bestValue: gradedData.grade.value,
          votes: gradedData.grade.votes,
          windowSize: _history.length,
        ),
        FieldVoteProgress(
          label: 'Cert',
          bestValue: gradedData.certNumber.value,
          votes: gradedData.certNumber.votes,
          windowSize: _history.length,
        ),
      ],
    ];

    final reason = isLocked
        ? 'Locked (${frame.mode.name}: ${_framesEvaluated}f)'
        : frame.mode == ScanMode.raw
            ? 'Votes: name=${cardNameVote.field.votes}/$_historyLengthLabel, #=${collectorVote.field.votes}/$_historyLengthLabel'
            : 'Votes: grader=${gradedData?.grader.votes ?? 0}, grade=${gradedData?.grade.votes ?? 0}, cert=${gradedData?.certNumber.votes ?? 0}';

    return ConsensusDecision(
      isLocked: isLocked,
      extractedData: extracted,
      fieldVotes: fieldVotes,
      sharpestCroppedCardJpegBytes: isLocked ? _sharpestJpegBytes : null,
      reason: reason,
    );
  }

  int get _historyLengthLabel => _history.length;

  List<String> _collectUniqueRawLines() {
    final seen = <String>{};
    final out = <String>[];
    for (final frame in _history) {
      for (final line in frame.rawLines) {
        final trimmed = line.trim();
        if (trimmed.isNotEmpty && seen.add(trimmed)) {
          out.add(trimmed);
        }
      }
    }
    return out;
  }

  _FieldVoteResult<String> _voteString(
    List<String?> values, {
    bool caseInsensitive = false,
    bool uppercase = false,
  }) {
    final counts = <String, int>{};
    final displayVariants = <String, Map<String, int>>{};
    final consecutiveTail = _countConsecutiveTailStrings(
      values,
      caseInsensitive: caseInsensitive,
      uppercase: uppercase,
    );

    for (final raw in values) {
      if (raw == null || raw.trim().isEmpty) {
        continue;
      }
      final trimmed = raw.trim();
      final key = uppercase
          ? trimmed.toUpperCase()
          : (caseInsensitive ? trimmed.toLowerCase() : trimmed);
      counts[key] = (counts[key] ?? 0) + 1;

      final display = uppercase ? trimmed.toUpperCase() : trimmed;
      final variants = displayVariants.putIfAbsent(key, () => {});
      variants[display] = (variants[display] ?? 0) + 1;
    }

    if (counts.isEmpty) {
      return const _FieldVoteResult<String>(
        field: ExtractedField<String>(),
        isStabilized: false,
      );
    }

    final sortedKeys = counts.keys.toList()
      ..sort((a, b) => counts[b]!.compareTo(counts[a]!));
    final bestKey = sortedKeys.first;
    final bestVotes = counts[bestKey]!;

    final variants = displayVariants[bestKey]!;
    final bestDisplay = (variants.keys.toList()
          ..sort((a, b) => variants[b]!.compareTo(variants[a]!)))
        .first;

    final alternates = sortedKeys
        .skip(1)
        .map((k) {
          final v = displayVariants[k]!;
          return (v.keys.toList()
                ..sort((a, b) => v[b]!.compareTo(v[a]!)))
              .first;
        })
        .toList(growable: false);

    final stabilized = bestVotes >= requiredMajorityVotes ||
        (consecutiveTail.key == bestKey && consecutiveTail.count >= 2);

    return _FieldVoteResult<String>(
      field: ExtractedField<String>(
        value: bestDisplay,
        votes: bestVotes,
        alternates: alternates,
      ),
      isStabilized: stabilized,
    );
  }

  _FieldVoteResult<String> _voteCollectorNumber(List<String?> values) {
    final exactResult = _voteString(values, uppercase: true);
    if (exactResult.isStabilized || !exactResult.field.hasValue) {
      return exactResult;
    }

    // Character-by-character majority voting fallback for same-length collector numbers.
    final nonEmpty = values
        .whereType<String>()
        .map((s) => s.trim().toUpperCase())
        .where((s) => s.isNotEmpty)
        .toList(growable: false);

    final byLength = <int, List<String>>{};
    for (final s in nonEmpty) {
      byLength.putIfAbsent(s.length, () => []).add(s);
    }
    if (byLength.isEmpty) {
      return exactResult;
    }

    final dominantEntry = byLength.entries.toList()
      ..sort((a, b) => b.value.length.compareTo(a.value.length));
    final group = dominantEntry.first.value;
    if (group.length < requiredMajorityVotes) {
      return exactResult;
    }

    final length = dominantEntry.first.key;
    final resolvedBuffer = StringBuffer();
    for (var idx = 0; idx < length; idx++) {
      final charCounts = <String, int>{};
      for (final sample in group) {
        final ch = sample[idx];
        charCounts[ch] = (charCounts[ch] ?? 0) + 1;
      }
      final bestChar = (charCounts.keys.toList()
            ..sort((a, b) => charCounts[b]!.compareTo(charCounts[a]!)))
          .first;
      resolvedBuffer.write(bestChar);
    }

    final candidate = resolvedBuffer.toString();
    final reparsed = CollectorNumberParser.parse(
      candidate,
      allowStandaloneGallery: true,
    );
    final finalValue = reparsed?.formatted ?? candidate;

    final alternates = nonEmpty
        .where((s) => s != finalValue)
        .toSet()
        .toList(growable: false);

    return _FieldVoteResult<String>(
      field: ExtractedField<String>(
        value: finalValue,
        votes: group.length,
        alternates: alternates,
      ),
      isStabilized: true,
    );
  }

  _FieldVoteResult<int> _voteInt(List<int?> values) {
    final counts = <int, int>{};
    for (final v in values) {
      if (v != null) {
        counts[v] = (counts[v] ?? 0) + 1;
      }
    }
    if (counts.isEmpty) {
      return const _FieldVoteResult<int>(
        field: ExtractedField<int>(),
        isStabilized: false,
      );
    }

    final sorted = counts.keys.toList()
      ..sort((a, b) => counts[b]!.compareTo(counts[a]!));
    final bestValue = sorted.first;
    final bestVotes = counts[bestValue]!;

    var consecutiveTail = 0;
    for (var i = values.length - 1; i >= 0; i--) {
      if (values[i] == bestValue) {
        consecutiveTail++;
      } else {
        break;
      }
    }

    return _FieldVoteResult<int>(
      field: ExtractedField<int>(
        value: bestValue,
        votes: bestVotes,
        alternates: sorted.skip(1).toList(growable: false),
      ),
      isStabilized:
          bestVotes >= requiredMajorityVotes || consecutiveTail >= 2,
    );
  }

  ({String? key, int count}) _countConsecutiveTailStrings(
    List<String?> values, {
    required bool caseInsensitive,
    required bool uppercase,
  }) {
    String? tailKey;
    var count = 0;
    for (var i = values.length - 1; i >= 0; i--) {
      final raw = values[i];
      if (raw == null || raw.trim().isEmpty) {
        break;
      }
      final trimmed = raw.trim();
      final key = uppercase
          ? trimmed.toUpperCase()
          : (caseInsensitive ? trimmed.toLowerCase() : trimmed);
      if (tailKey == null) {
        tailKey = key;
        count = 1;
      } else if (tailKey == key) {
        count++;
      } else {
        break;
      }
    }
    return (key: tailKey, count: count);
  }
}

class _FieldVoteResult<T> {
  const _FieldVoteResult({
    required this.field,
    required this.isStabilized,
  });

  final ExtractedField<T> field;
  final bool isStabilized;
}
