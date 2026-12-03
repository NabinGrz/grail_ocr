import 'collector_number_parser.dart';

class HpParser {
  const HpParser._();

  static final RegExp _hpPrefixPattern = RegExp(
    r'(?:\bHP\s*-?([0-9ODQIL|SBZG]{2,4})|(?:\b(?:WP|P)|N\.)\s*-?([0-9ODQIL|SBZG]{3,4}))\b',
    caseSensitive: false,
  );

  static final RegExp _hpSuffixPattern = RegExp(
    r'\b([0-9ODQIL|SBZG]{2,4})\s*HP\b',
    caseSensitive: false,
  );

  static final RegExp _bareHpPattern = RegExp(
    r'\b([0-9ODQIL|SBZG]{2,4})\b',
    caseSensitive: false,
  );

  static final RegExp _trailingExplicitHpPattern = RegExp(
    r'(?:^|\s+)(?:HP\s*-?([0-9ODQIL|SBZG]{2,4})(?:\s+\d)?|(?:WP|P)\s*-?([0-9ODQIL|SBZG]{3,4})(?:\s+\d)?|([0-9ODQIL|SBZG]{2,4})\s*HP)\s*$',
    caseSensitive: false,
  );

  static final RegExp _trailingBareHpPattern = RegExp(
    r'(?:^|\s+)-?([0-9ODQIL|SBZG]{2,4})(?:\s+\d)?\s*$',
    caseSensitive: false,
  );

  static final RegExp _lvPrefixPattern = RegExp(
    r'\bLV\.?$',
    caseSensitive: false,
  );

  /// Extracts card HP integer (`10..400`, divisible by `10`) from OCR text.
  static int? parse(
    String rawText, {
    bool allowBareNumber = false,
  }) =>
      parseWithRepairs(
        rawText,
        allowBareNumber: allowBareNumber,
      ).hp;

  /// Extracts card HP integer and records any OCR repairs applied
  /// (e.g. `hp_trailing_symbol_zero` for `-2100 -> 210`).
  static ({int? hp, List<String> repairs}) parseWithRepairs(
    String rawText, {
    bool allowBareNumber = false,
  }) {
    if (rawText.trim().isEmpty) {
      return (hp: null, repairs: const []);
    }

    final patterns = <RegExp>[
      _hpPrefixPattern,
      _hpSuffixPattern,
      if (allowBareNumber) _bareHpPattern,
    ];

    for (final pattern in patterns) {
      for (final match in pattern.allMatches(rawText)) {
        final rawGroup = (match.group(1) ??
            (match.groupCount >= 2 ? match.group(2) : null))!;
        final parsed = _parseDigitsCandidate(rawGroup);
        if (parsed != null) {
          return parsed;
        }
      }
    }
    return (hp: null, repairs: const []);
  }

  /// Extracts and strips trailing HP off a single name/header line while
  /// preserving numbers attached directly to names (`Porygon2`) and `Lv.` tokens.
  static ({String cleanedText, int? hp, List<String> repairs})
      stripAndParseTrailingHp(String rawLine) {
    final trimmed = rawLine.replaceAll(RegExp(r'\s+'), ' ').trim();
    if (trimmed.isEmpty) {
      return (cleanedText: '', hp: null, repairs: const []);
    }

    final explicitMatch = _trailingExplicitHpPattern.firstMatch(trimmed);
    if (explicitMatch != null) {
      final rawToken = (explicitMatch.group(1) ??
          explicitMatch.group(2) ??
          explicitMatch.group(3))!;
      final parsed = _parseDigitsCandidate(rawToken);
      if (parsed != null && parsed.hp != null) {
        final cleaned = trimmed.substring(0, explicitMatch.start).trim();
        return (
          cleanedText: cleaned,
          hp: parsed.hp,
          repairs: List<String>.unmodifiable(parsed.repairs),
        );
      }
    }

    final bareMatch = _trailingBareHpPattern.firstMatch(trimmed);
    if (bareMatch != null) {
      final prefix = trimmed.substring(0, bareMatch.start).trimRight();
      if (!_lvPrefixPattern.hasMatch(prefix)) {
        final parsed = _parseDigitsCandidate(bareMatch.group(1)!);
        if (parsed != null && parsed.hp != null) {
          final repairs = <String>[
            'split_trailing_hp',
            ...parsed.repairs,
          ];
          return (
            cleanedText: prefix.trim(),
            hp: parsed.hp,
            repairs: List<String>.unmodifiable(repairs),
          );
        }
      }
    }

    return (cleanedText: trimmed, hp: null, repairs: const []);
  }

  static ({int? hp, List<String> repairs})? _parseDigitsCandidate(
    String rawGroup,
  ) {
    if (!RegExp(r'\d').hasMatch(rawGroup)) {
      return null;
    }
    final digits = CollectorNumberParser.fixOcrDigits(rawGroup);
    if (digits.length >= 2 && digits.length <= 3) {
      final hp = int.tryParse(digits);
      if (hp != null && hp >= 10 && hp <= 400 && hp % 10 == 0) {
        return (hp: hp, repairs: const []);
      }
      return null;
    }
    if (digits.length == 4) {
      final prefixHp = int.tryParse(digits.substring(0, 3));
      if (prefixHp != null &&
          prefixHp >= 100 &&
          prefixHp <= 400 &&
          prefixHp % 10 == 0) {
        final repair = digits.endsWith('0')
            ? 'hp_trailing_symbol_zero'
            : 'hp_trailing_symbol_digit';
        return (hp: prefixHp, repairs: [repair]);
      }
    }
    return null;
  }
}
