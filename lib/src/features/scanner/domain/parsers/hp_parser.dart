import 'collector_number_parser.dart';

class HpParser {
  const HpParser._();

  static final RegExp _hpPrefixPattern = RegExp(
    r'\bHP\s*([0-9ODQIL|SBZG]{2,3})\b',
    caseSensitive: false,
  );

  static final RegExp _hpSuffixPattern = RegExp(
    r'\b([0-9ODQIL|SBZG]{2,3})\s*HP\b',
    caseSensitive: false,
  );

  static final RegExp _bareHpPattern = RegExp(
    r'\b([0-9ODQIL|SBZG]{2,3})\b',
    caseSensitive: false,
  );

  /// Extracts card HP integer (`10..400`, divisible by `10`) from OCR text.
  static int? parse(
    String rawText, {
    bool allowBareNumber = false,
  }) {
    if (rawText.trim().isEmpty) {
      return null;
    }

    final patterns = <RegExp>[
      _hpPrefixPattern,
      _hpSuffixPattern,
      if (allowBareNumber) _bareHpPattern,
    ];

    for (final pattern in patterns) {
      for (final match in pattern.allMatches(rawText)) {
        final rawGroup = match.group(1)!;
        if (!RegExp(r'\d').hasMatch(rawGroup)) {
          continue;
        }
        final digits = CollectorNumberParser.fixOcrDigits(rawGroup);
        if (digits.length < 2 || digits.length > 3) {
          continue;
        }
        final hp = int.tryParse(digits);
        if (hp != null && hp >= 10 && hp <= 400 && hp % 10 == 0) {
          return hp;
        }
      }
    }
    return null;
  }
}
