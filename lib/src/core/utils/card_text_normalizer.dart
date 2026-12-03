const Map<String, String> _diacriticReplacements = {
  'á': 'a',
  'à': 'a',
  'â': 'a',
  'ä': 'a',
  'ã': 'a',
  'å': 'a',
  'ā': 'a',
  'ă': 'a',
  'ą': 'a',
  'ç': 'c',
  'ć': 'c',
  'č': 'c',
  'ď': 'd',
  'đ': 'd',
  'é': 'e',
  'è': 'e',
  'ê': 'e',
  'ë': 'e',
  'ē': 'e',
  'ė': 'e',
  'ę': 'e',
  'ě': 'e',
  'í': 'i',
  'ì': 'i',
  'î': 'i',
  'ï': 'i',
  'ī': 'i',
  'į': 'i',
  'ñ': 'n',
  'ń': 'n',
  'ň': 'n',
  'ó': 'o',
  'ò': 'o',
  'ô': 'o',
  'ö': 'o',
  'õ': 'o',
  'ø': 'o',
  'ō': 'o',
  'ő': 'o',
  'ř': 'r',
  'ś': 's',
  'š': 's',
  'ş': 's',
  'ť': 't',
  'ú': 'u',
  'ù': 'u',
  'û': 'u',
  'ü': 'u',
  'ū': 'u',
  'ů': 'u',
  'ű': 'u',
  'ý': 'y',
  'ÿ': 'y',
  'ź': 'z',
  'ż': 'z',
  'ž': 'z',
  'æ': 'ae',
  'œ': 'oe',
  'ß': 'ss',
};

/// Normalizes a card name identically to `tools/build_card_db.py`.
///
/// Lowercases, strips diacritics, replaces non-alphanumeric runs with spaces,
/// and collapses whitespace.
String normalizeName(String name) {
  final buffer = StringBuffer();
  for (final rune in name.toLowerCase().runes) {
    // Skip Unicode combining diacritical marks.
    if (rune >= 0x0300 && rune <= 0x036F) {
      continue;
    }
    final char = String.fromCharCode(rune);
    buffer.write(_diacriticReplacements[char] ?? char);
  }
  final alnumOnly = buffer.toString().replaceAll(RegExp(r'[^a-z0-9]+'), ' ');
  return alnumOnly.trim().replaceAll(RegExp(r'\s+'), ' ');
}

/// Normalizes a collector number identically to `tools/build_card_db.py`.
///
/// Trims and uppercases, stripping leading zeros only when every character is
/// an ASCII digit (`001` -> `1`, `000` -> `0`, `TG05` -> `TG05`).
String normalizeNumber(String localId) {
  final cleaned = localId.trim().toUpperCase();
  if (cleaned.isEmpty) {
    return '';
  }
  if (RegExp(r'^[0-9]+$').hasMatch(cleaned)) {
    final stripped = cleaned.replaceFirst(RegExp(r'^0+'), '');
    return stripped.isEmpty ? '0' : stripped;
  }
  return cleaned;
}
