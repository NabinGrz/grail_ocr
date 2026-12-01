import 'dart:math' as math;

import '../../data/vision/frame_preprocessor.dart';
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
    this.sharpestCroppedCard,
    this.reason = '',
  });

  final bool isLocked;
  final ExtractedCardData extractedData;
  final List<FieldVoteProgress> fieldVotes;
  final CroppedCardSnapshot? sharpestCroppedCard;
  final String reason;
}

/// Rolling 5-frame field-level voter that stabilizes extracted OCR fields,
/// merges minor 1-character `cardName` jitter, and retains the sharpest raw
/// card crop for single-pass JPEG encoding upon lock.
class ScanConsensusTracker {
  ScanConsensusTracker({
    this.windowSize = 5,
    this.requiredVotesToStabilize = 2,
    this.charMajorityMinSamples = 3,
  });

  final int windowSize;
  final int requiredVotesToStabilize;
  final int charMajorityMinSamples;

  final List<FrameExtractionResult> _history = [];
  int _framesEvaluated = 0;
  double _bestSharpness = -1.0;
  double _bestGlareRatio = 0.0;
  CroppedCardSnapshot? _sharpestCroppedCard;

  List<FrameExtractionResult> get history => List.unmodifiable(_history);

  void reset() {
    _history.clear();
    _framesEvaluated = 0;
    _bestSharpness = -1.0;
    _bestGlareRatio = 0.0;
    _sharpestCroppedCard = null;
  }

  ConsensusDecision recordFrame(FrameExtractionResult frame) {
    _framesEvaluated++;
    _history.add(frame);
    if (_history.length > windowSize) {
      _history.removeAt(0);
    }

    if (frame.croppedCard != null && frame.sharpnessScore > _bestSharpness) {
      _bestSharpness = frame.sharpnessScore;
      _bestGlareRatio = frame.glareRatio;
      _sharpestCroppedCard = frame.croppedCard;
    }

    final cardNameVote = _voteCardName(_history);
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
        ? ((collectorVote.isStabilized && cardNameVote.isStabilized) ||
            (collectorVote.isStabilized &&
                hpVote.isStabilized &&
                cardNameVote.field.hasValue))
        : (graderStabilized &&
            gradeStabilized &&
            (certFromBarcode ||
                certOcrVotes >= requiredVotesToStabilize ||
                cardNameVote.field.votes >= requiredVotesToStabilize));

    final metrics = CaptureMetrics(
      framesEvaluated: _framesEvaluated,
      sharpnessScore:
          _bestSharpness >= 0 ? _bestSharpness : frame.sharpnessScore,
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
            ? 'Votes: name=${cardNameVote.field.votes}/${_history.length}, #=${collectorVote.field.votes}/${_history.length}, hp=${hpVote.field.votes}/${_history.length}'
            : 'Votes: grader=${gradedData?.grader.votes ?? 0}, grade=${gradedData?.grade.votes ?? 0}, cert=${gradedData?.certNumber.votes ?? 0}';

    return ConsensusDecision(
      isLocked: isLocked,
      extractedData: extracted,
      fieldVotes: fieldVotes,
      sharpestCroppedCard: isLocked ? _sharpestCroppedCard : null,
      reason: reason,
    );
  }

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

  /// Normalizes `cardName` (trim, collapse spaces, strip edge punctuation
  /// `.,;:'"`, case-insensitive) and merges minor 1-character Levenshtein
  /// jitter (for keys length >= 5) into the highest-frequency bucket (breaking
  /// ties by peak frame sharpness).
  _FieldVoteResult<String> _voteCardName(List<FrameExtractionResult> frames) {
    final exactCounts = <String, int>{};
    final maxSharpness = <String, double>{};
    final displayVariants = <String, Map<String, int>>{};
    final variantSharpness = <String, double>{};

    for (final frame in frames) {
      final cleanedDisplay = _cleanNameDisplay(frame.cardName);
      if (cleanedDisplay == null) {
        continue;
      }
      final key = cleanedDisplay.toLowerCase();
      exactCounts[key] = (exactCounts[key] ?? 0) + 1;
      final prevKeySharp = maxSharpness[key] ?? -1.0;
      if (frame.sharpnessScore > prevKeySharp) {
        maxSharpness[key] = frame.sharpnessScore;
      }

      final variants = displayVariants.putIfAbsent(key, () => {});
      variants[cleanedDisplay] = (variants[cleanedDisplay] ?? 0) + 1;
      final prevVarSharp = variantSharpness[cleanedDisplay] ?? -1.0;
      if (frame.sharpnessScore > prevVarSharp) {
        variantSharpness[cleanedDisplay] = frame.sharpnessScore;
      }
    }

    if (exactCounts.isEmpty) {
      return const _FieldVoteResult<String>(
        field: ExtractedField<String>(),
        isStabilized: false,
      );
    }

    final sortedKeys = exactCounts.keys.toList()
      ..sort((a, b) {
        final countDiff = exactCounts[b]!.compareTo(exactCounts[a]!);
        if (countDiff != 0) {
          return countDiff;
        }
        final sharpDiff =
            (maxSharpness[b] ?? 0.0).compareTo(maxSharpness[a] ?? 0.0);
        return sharpDiff != 0 ? sharpDiff : a.compareTo(b);
      });

    // Merge minor 1-char Levenshtein jitter into higher-frequency canonical keys.
    final mergedCounts = <String, int>{};
    final mergedSharpness = <String, double>{};
    final mergedDisplays = <String, Map<String, int>>{};

    for (final key in sortedKeys) {
      String? targetCanonical;
      if (key.length >= 5) {
        for (final existing in mergedCounts.keys) {
          if (existing.length >= 5 && _levenshteinDistance(key, existing) <= 1) {
            targetCanonical = existing;
            break;
          }
        }
      }

      final canonical = targetCanonical ?? key;
      mergedCounts[canonical] = (mergedCounts[canonical] ?? 0) + exactCounts[key]!;
      final keySharp = maxSharpness[key] ?? 0.0;
      if (keySharp > (mergedSharpness[canonical] ?? -1.0)) {
        mergedSharpness[canonical] = keySharp;
      }
      final bucketVariants = mergedDisplays.putIfAbsent(canonical, () => {});
      for (final entry in displayVariants[key]!.entries) {
        bucketVariants[entry.key] =
            (bucketVariants[entry.key] ?? 0) + entry.value;
      }
    }

    final rankedCanonicals = mergedCounts.keys.toList()
      ..sort((a, b) {
        final countDiff = mergedCounts[b]!.compareTo(mergedCounts[a]!);
        if (countDiff != 0) {
          return countDiff;
        }
        return (mergedSharpness[b] ?? 0.0)
            .compareTo(mergedSharpness[a] ?? 0.0);
      });
    final bestCanonical = rankedCanonicals.first;
    final bestVotes = mergedCounts[bestCanonical]!;

    final bestDisplay =
        _pickTopVariant(mergedDisplays[bestCanonical]!, variantSharpness);
    final alternates = rankedCanonicals
        .skip(1)
        .map((c) => _pickTopVariant(mergedDisplays[c]!, variantSharpness))
        .toList(growable: false);

    return _FieldVoteResult<String>(
      field: ExtractedField<String>(
        value: bestDisplay,
        votes: bestVotes,
        alternates: alternates,
      ),
      isStabilized: bestVotes >= requiredVotesToStabilize,
    );
  }

  static String? _cleanNameDisplay(String? raw) {
    if (raw == null) {
      return null;
    }
    var cleaned = raw.trim().replaceAll(RegExp(r'\s+'), ' ');
    cleaned = cleaned.replaceAll(RegExp(r'''^[.,;:'"]+|[,.;:'"]+$'''), '').trim();
    return cleaned.isEmpty ? null : cleaned;
  }

  static String _pickTopVariant(
    Map<String, int> variants, [
    Map<String, double> variantSharpness = const {},
  ]) {
    return (variants.keys.toList()
          ..sort((a, b) {
            final countDiff = variants[b]!.compareTo(variants[a]!);
            if (countDiff != 0) {
              return countDiff;
            }
            final sharpDiff = (variantSharpness[b] ?? 0.0)
                .compareTo(variantSharpness[a] ?? 0.0);
            return sharpDiff != 0 ? sharpDiff : a.compareTo(b);
          }))
        .first;
  }

  static int _levenshteinDistance(String a, String b) {
    if (a == b) {
      return 0;
    }
    if ((a.length - b.length).abs() > 1) {
      // Early out when length difference already exceeds threshold 1.
      return (a.length - b.length).abs();
    }
    final prev = List<int>.generate(b.length + 1, (i) => i);
    final curr = List<int>.filled(b.length + 1, 0);

    for (var i = 1; i <= a.length; i++) {
      curr[0] = i;
      for (var j = 1; j <= b.length; j++) {
        final cost = a[i - 1] == b[j - 1] ? 0 : 1;
        curr[j] = math.min(
          math.min(curr[j - 1] + 1, prev[j] + 1),
          prev[j - 1] + cost,
        );
      }
      for (var j = 0; j <= b.length; j++) {
        prev[j] = curr[j];
      }
    }
    return prev[b.length];
  }

  _FieldVoteResult<String> _voteString(
    List<String?> values, {
    bool caseInsensitive = false,
    bool uppercase = false,
  }) {
    final counts = <String, int>{};
    final displayVariants = <String, Map<String, int>>{};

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

    final bestDisplay = _pickTopVariant(displayVariants[bestKey]!);
    final alternates = sortedKeys
        .skip(1)
        .map((k) => _pickTopVariant(displayVariants[k]!))
        .toList(growable: false);

    return _FieldVoteResult<String>(
      field: ExtractedField<String>(
        value: bestDisplay,
        votes: bestVotes,
        alternates: alternates,
      ),
      isStabilized: bestVotes >= requiredVotesToStabilize,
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
    if (group.length < charMajorityMinSamples) {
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

    return _FieldVoteResult<int>(
      field: ExtractedField<int>(
        value: bestValue,
        votes: bestVotes,
        alternates: sorted.skip(1).toList(growable: false),
      ),
      isStabilized: bestVotes >= requiredVotesToStabilize,
    );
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
