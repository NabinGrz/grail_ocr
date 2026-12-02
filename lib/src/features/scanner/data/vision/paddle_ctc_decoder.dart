import 'dart:math' as math;

class DecodedCtcResult {
  const DecodedCtcResult({
    required this.text,
    required this.confidence,
  });

  final String text;
  final double confidence;
}

/// Pure-Dart greedy CTC decoder aligned to PaddleOCR `rec.onnx` + `dict.txt`.
///
/// Verified model contract (`assets/models/paddle_ocr/rec.onnx` + `dict.txt`):
/// - Output shape: `[1, T, 438]` (`C = 438`)
/// - `dict.txt` token count: `N = 436` (no `' '` token inside `dict.txt`)
/// - Index `0`: CTC `<blank>` token (dropped after duplicate collapse)
/// - Indices `1..N`: `dict.txt[idx - 1]`
/// - Index `N + 1` (`437`): trailing space token `' '` (`use_space_char=True`)
class PaddleCtcDecoder {
  PaddleCtcDecoder(
    List<String> dictionaryTokens, {
    int? expectedClassCount,
  })  : tokens = List<String>.unmodifiable(dictionaryTokens),
        hasTrailingSpaceToken = expectedClassCount != null
            ? expectedClassCount == dictionaryTokens.length + 2
            : !dictionaryTokens.contains(' ');

  factory PaddleCtcDecoder.fromDictContent(
    String content, {
    int? expectedClassCount,
  }) {
    final lines = content
        .split(RegExp(r'\r?\n'))
        .where((line) => line.isNotEmpty)
        .toList(growable: false);
    return PaddleCtcDecoder(lines, expectedClassCount: expectedClassCount);
  }

  static const int blankIndex = 0;

  final List<String> tokens;
  final bool hasTrailingSpaceToken;

  int get numClasses => 1 + tokens.length + (hasTrailingSpaceToken ? 1 : 0);

  DecodedCtcResult decodeMatrix(List<List<double>> timeStepRows) {
    if (timeStepRows.isEmpty) {
      return const DecodedCtcResult(text: '', confidence: 0.0);
    }
    final cols = timeStepRows.first.length;
    final flat = List<double>.filled(timeStepRows.length * cols, 0.0);
    for (var t = 0; t < timeStepRows.length; t++) {
      final row = timeStepRows[t];
      final offset = t * cols;
      for (var c = 0; c < cols; c++) {
        flat[offset + c] = row[c];
      }
    }
    return decode(flat, timeSteps: timeStepRows.length, numClasses: cols);
  }

  DecodedCtcResult decode(
    List<num> flattenedScores, {
    required int timeSteps,
    required int numClasses,
  }) {
    if (timeSteps <= 0 || numClasses <= 0) {
      return const DecodedCtcResult(text: '', confidence: 0.0);
    }
    final requiredLength = timeSteps * numClasses;
    if (flattenedScores.length < requiredLength) {
      throw ArgumentError(
        'CTC buffer length ${flattenedScores.length} is smaller than '
        '$timeSteps * $numClasses ($requiredLength).',
      );
    }

    final buffer = StringBuffer();
    var prevIdx = -1;
    var confidenceSum = 0.0;
    var keptSteps = 0;

    for (var t = 0; t < timeSteps; t++) {
      final rowOffset = t * numClasses;
      var bestIdx = 0;
      var bestVal = flattenedScores[rowOffset].toDouble();
      var minVal = bestVal;
      var rowSum = bestVal;

      for (var c = 1; c < numClasses; c++) {
        final v = flattenedScores[rowOffset + c].toDouble();
        rowSum += v;
        if (v < minVal) {
          minVal = v;
        }
        if (v > bestVal) {
          bestVal = v;
          bestIdx = c;
        }
      }

      if (bestIdx == prevIdx) {
        continue;
      }
      prevIdx = bestIdx;

      if (bestIdx == blankIndex) {
        continue;
      }

      final mappedChar = _tokenForClassIndex(bestIdx);
      if (mappedChar == null) {
        continue;
      }

      buffer.write(mappedChar);
      confidenceSum += _stepProbability(
        flattenedScores: flattenedScores,
        rowOffset: rowOffset,
        numClasses: numClasses,
        bestVal: bestVal,
        minVal: minVal,
        rowSum: rowSum,
      );
      keptSteps += 1;
    }

    final text = buffer.toString().trim();
    final confidence = keptSteps > 0 ? confidenceSum / keptSteps : 0.0;
    return DecodedCtcResult(text: text, confidence: confidence);
  }

  String? _tokenForClassIndex(int classIndex) {
    final dictIndex = classIndex - 1;
    if (dictIndex >= 0 && dictIndex < tokens.length) {
      return tokens[dictIndex];
    }
    if (hasTrailingSpaceToken && dictIndex == tokens.length) {
      return ' ';
    }
    return null;
  }

  static double _stepProbability({
    required List<num> flattenedScores,
    required int rowOffset,
    required int numClasses,
    required double bestVal,
    required double minVal,
    required double rowSum,
  }) {
    // rec.onnx ends with Softmax, so rows are already probabilities in [0, 1].
    final alreadyProbabilities =
        minVal >= -1e-4 && bestVal <= 1.0001 && (rowSum - 1.0).abs() <= 0.05;
    if (alreadyProbabilities) {
      return bestVal.clamp(0.0, 1.0);
    }

    var expSum = 0.0;
    for (var c = 0; c < numClasses; c++) {
      expSum += math.exp(flattenedScores[rowOffset + c].toDouble() - bestVal);
    }
    if (expSum <= 0.0) {
      return 0.0;
    }
    return (1.0 / expSum).clamp(0.0, 1.0);
  }
}
