import '../../../../core/utils/card_text_normalizer.dart';
import '../entities/parsed_ocr_data.dart';

class BottomMetadataMatch {
  const BottomMetadataMatch({
    this.setCode,
    this.regulationMark,
  });

  final String? setCode;
  final String? regulationMark;
}

class CollectorNumberParser {
  const CollectorNumberParser._();

  static const Map<String, String> _ocrDigitMap = {
    'O': '0',
    'D': '0',
    'Q': '0',
    'I': '1',
    'L': '1',
    '|': '1',
    'S': '5',
    'B': '8',
    'Z': '2',
    'G': '6',
  };

  static const String _tgVariants = r'TG|T6|1G|7G';
  static const String _ggVariants = r'GG|6G|G6';
  static const String _otherSubsetPrefixes = r'SV|RC|SH';
  static const String _allSubsetPrefixes =
      '$_tgVariants|$_ggVariants|$_otherSubsetPrefixes';

  static final RegExp _trailingRarityPattern = RegExp(r'[★☆✦✧*+•●◆■▲▼※]+');

  static final RegExp _fusedSubsetRegPattern = RegExp(
    '(?:^|\\s)([D-J])(?=(?:$_allSubsetPrefixes)\\s*[0-9ODQIL|SBZG]{1,3}\\s*/)',
    caseSensitive: false,
  );

  // Leading [E,F,H,J] before 1..4 digits/digits (letters never used as digits)
  // OR leading [D-J] before a 3-digit numeric collector number (excluding subset prefixes like G6/GG/T6).
  static final RegExp _fusedNumericRegPattern = RegExp(
    r'(?:^|\s)(?:([EFHJ])(?=[0-9ODQIL|SBZG]{1,4}\s*/\s*[0-9ODQIL|SBZG]{1,4})|([D-J])(?=(?!G|6)[0-9ODQIL|SBZG]{3}\s*/\s*[0-9ODQIL|SBZG]{2,4}))',
    caseSensitive: false,
  );

  static final RegExp _galleryFractionPattern = RegExp(
    '\\b($_allSubsetPrefixes)\\s*([0-9ODQIL|SBZG]{1,4})\\s*/\\s*($_allSubsetPrefixes)?\\s*([0-9ODQIL|SBZG]{1,4})\\b',
    caseSensitive: false,
  );

  static final RegExp _numericFractionPattern = RegExp(
    r'(?<![A-Z0-9])([0-9ODQIL|SBZG]{1,4})\s*/\s*([0-9ODQIL|SBZG]{1,4})(?![A-Z0-9])',
    caseSensitive: false,
  );

  static final RegExp _svpPromoPattern = RegExp(
    r'\bSVP(?:\s+EN)?\s*([0-9ODQIL|SBZG]{1,4})\b',
    caseSensitive: false,
  );

  static final RegExp _prefixedPromoPattern = RegExp(
    r'\b(SWSH|SM|XY|BW)\s*([0-9ODQIL|SBZG]{1,4})\b',
    caseSensitive: false,
  );

  static final RegExp _standaloneGalleryPattern = RegExp(
    r'\b(TG|GG|SV|RC|SH)\s*([0-9ODQIL|SBZG]{1,4})\b',
    caseSensitive: false,
  );

  static final RegExp _regAndSetCodePattern = RegExp(
    r'\b([D-J])\s+(?=[A-Z0-9]*[A-Z])([A-Z0-9]{2,4})(?:\s+(?:EN|JP))?\b',
  );

  static final RegExp _setCodePattern = RegExp(
    r'\b(?!EN\b|JP\b|HP\b|EX\b|GX\b|TG\b|GG\b|SV\b|RC\b|SH\b|SM\b|XY\b|BW\b)(?=[A-Z0-9]*[A-Z]{2})([A-Z0-9]{2,4})\b',
  );

  static final RegExp _standaloneRegMarkPattern = RegExp(r'\b([D-J])\b');

  /// Normalizes OCR digit confusions strictly inside a numeric segment.
  static String fixOcrDigits(String segment) {
    final upper = segment.toUpperCase();
    final buffer = StringBuffer();
    for (var i = 0; i < upper.length; i++) {
      final ch = upper[i];
      if (ch.codeUnitAt(0) >= 48 && ch.codeUnitAt(0) <= 57) {
        buffer.write(ch);
      } else {
        final mapped = _ocrDigitMap[ch];
        if (mapped != null) {
          buffer.write(mapped);
        }
      }
    }
    return buffer.toString();
  }

  /// Strips trailing rarity symbols (`★`, `*`, `+`) and detaches fused leading
  /// regulation marks (`F108/195★` -> `F 108/195`, `ETG29/TG30*` -> `E TG29/TG30`).
  static ({String text, String? fusedRegulationMark}) _preprocessBottomText(
    String rawText,
  ) {
    var working = rawText
        .replaceAll('\n', ' ')
        .replaceAll(_trailingRarityPattern, ' ')
        .replaceAll(RegExp(r'\s+'), ' ')
        .trim();

    String? fusedReg;

    working = working.replaceAllMapped(_fusedSubsetRegPattern, (m) {
      final reg = m.group(1)!.toUpperCase();
      fusedReg ??= reg;
      final prefixSpace = m.group(0)!.startsWith(' ') ? ' ' : '';
      return '$prefixSpace$reg ';
    });

    working = working.replaceAllMapped(_fusedNumericRegPattern, (m) {
      final reg = (m.group(1) ?? m.group(2))!.toUpperCase();
      fusedReg ??= reg;
      final prefixSpace = m.group(0)!.startsWith(' ') ? ' ' : '';
      return '$prefixSpace$reg ';
    });

    return (text: working, fusedRegulationMark: fusedReg);
  }

  static String? _canonicalSubsetPrefix(String rawPrefix, {String? peer}) {
    final upper = rawPrefix.toUpperCase();
    final peerUpper = peer?.toUpperCase();

    const tgSet = {'TG', 'T6', '1G', '7G'};
    const ggSet = {'GG', '6G', 'G6'};

    if (tgSet.contains(upper)) {
      return 'TG';
    }
    if (ggSet.contains(upper)) {
      return 'GG';
    }
    if (const {'SV', 'RC', 'SH'}.contains(upper)) {
      return upper;
    }
    if (peerUpper != null) {
      if (tgSet.contains(peerUpper)) {
        return 'TG';
      }
      if (ggSet.contains(peerUpper)) {
        return 'GG';
      }
    }
    return null;
  }

  /// Extracts a strict Pokémon collector pattern from OCR text.
  ///
  /// Handles fused regulation marks (`F108/195★`, `ETG29/TG30*`), trailing rarity
  /// symbols, and subset prefix OCR repairs (`T6/1G/7G -> TG`, `6G/G6 -> GG`).
  static CollectorNumberMatch? parse(
    String rawText, {
    bool allowStandaloneGallery = false,
  }) {
    if (rawText.trim().isEmpty) {
      return null;
    }

    final prepared = _preprocessBottomText(rawText);
    final normalizedInput = prepared.text;

    // 1. Gallery / subset fraction: TG15/TG30, GG36/GG70, SV044/SV122, RC01/RC32
    for (final galleryMatch
        in _galleryFractionPattern.allMatches(normalizedInput)) {
      final rawLeftPrefix = galleryMatch.group(1)!.toUpperCase();
      final rawNum = galleryMatch.group(2)!;
      final rawRightPrefix = galleryMatch.group(3)?.toUpperCase();
      final rawDen = galleryMatch.group(4)!;

      final leftPrefix =
          _canonicalSubsetPrefix(rawLeftPrefix, peer: rawRightPrefix);
      final rightPrefix = _canonicalSubsetPrefix(
        rawRightPrefix ?? rawLeftPrefix,
        peer: leftPrefix ?? rawLeftPrefix,
      );
      if (leftPrefix == null || rightPrefix == null) {
        continue;
      }

      // Only accept mixed-digit prefix repairs (e.g. T6, 1G, 7G, 6G, G6) when
      // paired as a matching TG/GG family so random hex/words don't false-match.
      if (leftPrefix != rightPrefix && rawRightPrefix != null) {
        continue;
      }

      final numDigits = fixOcrDigits(rawNum);
      final denDigits = fixOcrDigits(rawDen);
      final den = int.tryParse(denDigits);
      if (numDigits.isNotEmpty && den != null && den > 0) {
        return CollectorNumberMatch(
          rawText: galleryMatch.group(0)!,
          formatted: '$leftPrefix$numDigits/$rightPrefix$denDigits',
          numerator: normalizeNumber('$leftPrefix$numDigits'),
          denominator: den,
          regulationMarkHint: prepared.fusedRegulationMark,
        );
      }
    }

    // 2. Standard fraction: NNN/DDD (e.g., 198/191, O25 / l98, 198/19I)
    for (final match in _numericFractionPattern.allMatches(normalizedInput)) {
      final numRaw = match.group(1)!;
      final denRaw = match.group(2)!;
      if (!RegExp(r'\d').hasMatch(numRaw) && !RegExp(r'\d').hasMatch(denRaw)) {
        continue;
      }
      final numDigits = fixOcrDigits(numRaw);
      final denDigits = fixOcrDigits(denRaw);
      final den = int.tryParse(denDigits);
      if (numDigits.isNotEmpty && den != null && den > 0) {
        return CollectorNumberMatch(
          rawText: match.group(0)!,
          formatted: '$numDigits/$denDigits',
          numerator: normalizeNumber(numDigits),
          denominator: den,
          regulationMarkHint: prepared.fusedRegulationMark,
        );
      }
    }

    // 3. Scarlet & Violet Black Star Promos (`SVP 044`, `SVP EN 044`).
    final svpMatch = _svpPromoPattern.firstMatch(normalizedInput);
    if (svpMatch != null && RegExp(r'\d').hasMatch(svpMatch.group(1)!)) {
      final numDigits = fixOcrDigits(svpMatch.group(1)!);
      if (numDigits.isNotEmpty) {
        return CollectorNumberMatch(
          rawText: svpMatch.group(0)!,
          formatted: 'SVP $numDigits',
          numerator: normalizeNumber(numDigits),
          setCodeHint: 'SVP',
          regulationMarkHint: prepared.fusedRegulationMark,
        );
      }
    }

    // 4. Prefixed promos (`SWSH123`, `SWSH 123`, `SM210`, `XY01`, `BW01`).
    final promoMatch = _prefixedPromoPattern.firstMatch(normalizedInput);
    if (promoMatch != null && RegExp(r'\d').hasMatch(promoMatch.group(2)!)) {
      final prefix = promoMatch.group(1)!.toUpperCase();
      final numDigits = fixOcrDigits(promoMatch.group(2)!);
      if (numDigits.isNotEmpty) {
        return CollectorNumberMatch(
          rawText: promoMatch.group(0)!,
          formatted: '$prefix$numDigits',
          numerator: normalizeNumber('$prefix$numDigits'),
          regulationMarkHint: prepared.fusedRegulationMark,
        );
      }
    }

    // 5. Optional standalone gallery codes (for slab labels like `#GG36`).
    if (allowStandaloneGallery) {
      final standaloneGallery =
          _standaloneGalleryPattern.firstMatch(normalizedInput);
      if (standaloneGallery != null &&
          RegExp(r'\d').hasMatch(standaloneGallery.group(2)!)) {
        final prefix = standaloneGallery.group(1)!.toUpperCase();
        final numDigits = fixOcrDigits(standaloneGallery.group(2)!);
        if (numDigits.isNotEmpty) {
          return CollectorNumberMatch(
            rawText: standaloneGallery.group(0)!,
            formatted: '$prefix$numDigits',
            numerator: normalizeNumber('$prefix$numDigits'),
          );
        }
      }
    }

    return null;
  }

  /// Extracts `setCode` (2-4 uppercase alnum, excluding EN/JP) and
  /// `regulationMark` (`D`-`J`) from bottom-strip OCR.
  static BottomMetadataMatch parseBottomMetadata(String rawText) {
    final prepared = _preprocessBottomText(rawText);
    final upper = prepared.text.toUpperCase();

    final regAndSet = _regAndSetCodePattern.firstMatch(upper);
    if (regAndSet != null) {
      final code = regAndSet.group(2)!;
      if (code != 'EN' && code != 'JP') {
        return BottomMetadataMatch(
          regulationMark: regAndSet.group(1),
          setCode: code,
        );
      }
    }

    final setMatch = _setCodePattern.firstMatch(upper);
    final regMatch = _standaloneRegMarkPattern.firstMatch(upper);
    return BottomMetadataMatch(
      setCode: setMatch?.group(1),
      regulationMark: prepared.fusedRegulationMark ?? regMatch?.group(1),
    );
  }
}
