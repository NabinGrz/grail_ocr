import '../../../../core/utils/card_text_normalizer.dart';
import '../entities/parsed_ocr_data.dart';

class BottomMetadataMatch {
  const BottomMetadataMatch({
    this.setCode,
    this.regulationMark,
    this.repairs = const [],
  });

  final String? setCode;
  final String? regulationMark;
  final List<String> repairs;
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

  static final RegExp _rarityCuePattern = RegExp(
    r'[★☆✦✧•●◆■▲▼※]|(?:\d|\s)\*(?=\s|$)|(?:^|\s)\*(?=\s|$)',
  );

  static final RegExp _illusCuePattern = RegExp(
    r'\b(?:ILLUS|ILLU|ILUS|TLUS|LLUS|LUS|LYS)\b\.?',
    caseSensitive: false,
  );

  static final RegExp _langCuePattern = RegExp(
    r'(?:^|\s)(?:EN|JP)(?=\s|$|[.,])',
  );

  static final RegExp _regCuePattern = RegExp(
    r'(?:^|\s)([D-J])(?=\s+[A-Z0-9]{2,4}\b|\s+\d{1,4}(?:\s|/|$))',
  );

  static final RegExp _setCueBeforeNumberPattern = RegExp(
    r'\b([A-Z][A-Z0-9]{2})\s+[0-9ODQIL|SBZG]{1,4}\s+[0-9]{2,3}\b',
  );

  static const Set<String> _nonSetCueStopwords = {
    'THE',
    'AND',
    'FOR',
    'NOT',
    'YOU',
    'YUR',
    'OUR',
    'ITS',
    'HIS',
    'HER',
    'WHO',
    'ANY',
    'ALL',
    'ONE',
    'TWO',
    'PUT',
    'USE',
    'OUT',
    'END',
    'NEW',
    'OLD',
    'MAX',
    'DMG',
    'ATK',
    'DEF',
    'TAG',
    'ARE',
    'CAN',
    'MAY',
    'HAS',
    'HAD',
    'WAS',
    'GET',
    'SET',
    'ADD',
    'TOP',
    'PER',
    'DAY',
    'LV',
    'VF',
    'OPPA',
    'OPPAN',
    'OPP',
    'OPPONENT',
    'LYS',
    'TLUS',
    'LLUS',
    'LUS',
    'ILLUS',
    'ILLU',
    'ILUS',
    'ILL',
    'TEAM',
    'KO',
    'NOW',
    'WAY',
    'OWN',
    'SEE',
    'IF',
    'IS',
    'IN',
    'ON',
    'AT',
    'TO',
    'OF',
    'OR',
    'BY',
    'AS',
    'SO',
    'DO',
    'GO',
    'NO',
    'UP',
    'MY',
    'WE',
    'HE',
    'BE',
    'DOES',
    'TAKE',
    'TAKES',
    'CARD',
    'CARDS',
    'PRIZE',
    'TURN',
    'FROM',
    'WITH',
    'THIS',
    'THAT',
    'HAVE',
    'WHEN',
    'ONLY',
    'ONCE',
    'EACH',
    'DONE',
    'INTO',
    'UPON',
    'MORE',
    'THAN',
    'LOST',
    'ZONE',
    'DECK',
    'HAND',
    'MIN',
    'RUN',
    'EN',
    'JP',
    'HP',
    'EX',
    'GX',
    'VMAX',
    'VSTAR',
    'TG',
    'GG',
    'SV',
    'RC',
    'SH',
    'SM',
    'XY',
    'BW',
    'PSA',
    'CGC',
    'BGS',
    'SGC',
    'GEM',
    'MINT',
    'MT',
    'POKEMON',
    'ENGLISH',
    'JAPANESE',
    'STAGE',
    'BASIC',
  };

  static final RegExp _fusedSlashlessRegPattern = RegExp(
    r'(?:^|\s)([EFHJ])(?=[0-9]{3}\s+[0-9]{2,3}(?:\s|$))',
    caseSensitive: false,
  );

  static final RegExp _slashlessFractionPattern = RegExp(
    r'(?<![A-Z0-9\-\+x×©\$\.])([0-9ODQIL|SBZG]{1,4})\s+([0-9ODQIL|SBZG]{2,3})(?![A-Z0-9%/\-])',
    caseSensitive: false,
  );

  static final RegExp _gluedSixDigitPattern = RegExp(
    r'(?<![A-Z0-9\-\+x×©\$\.])([0-9ODQIL|SBZG]{6})(?![A-Z0-9%/\-])',
    caseSensitive: false,
  );

  static final RegExp _slashlessBeforeRejectPattern = RegExp(
    r'(?:[-+x×©$]|(?:\b(?:HP|LV\.?|DMG|DAMAGE|TURN|ROUND|YEAR)))$',
    caseSensitive: false,
  );

  static final RegExp _slashlessAfterRejectPattern = RegExp(
    r'^(?:%|HP\b|DMG\b|DAMAGE\b)',
    caseSensitive: false,
  );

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
    '(?<![A-Z0-9.])([D-JC6])(?!\\.)\\s+(?=[A-Z0-9]*[A-Z])([A-Z0-9]{2,5})(?=\\s+(?:EN|JP)\\b|\\s+(?:(?:$_allSubsetPrefixes)\\s*)?[0-9ODQIL|SBZG]{1,4}(?:\\s*/\\s*(?:$_allSubsetPrefixes)?\\s*|\\s+)[0-9]{2,3}\\b|\\s*\$)',
  );

  static final RegExp _setWithLangPattern = RegExp(
    r'\b([A-Z0-9]{2,5})\s+(?:EN|JP)\b',
  );

  static final RegExp _setBeforeNumberPattern = RegExp(
    '\\b([A-Z0-9]{3,5})\\s+(?:(?:$_allSubsetPrefixes)\\s*)?[0-9ODQIL|SBZG]{1,4}(?:\\s*/\\s*(?:$_allSubsetPrefixes)?\\s*|\\s+)[0-9]{2,3}\\b',
  );

  static final RegExp _regBeforeNumberPattern = RegExp(
    '(?<![A-Z0-9.])([D-J])(?!\\.)\\s+(?=(?:(?:$_allSubsetPrefixes)\\s*)?[0-9ODQIL|SBZG]{1,4}(?:\\s*/\\s*(?:$_allSubsetPrefixes)?\\s*|\\s+)[0-9]{2,3}\\b)',
  );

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
  static ({
    String text,
    String? fusedRegulationMark,
    bool hasRarityCue,
  }) _preprocessBottomText(
    String rawText,
  ) {
    final hasRarityCue = _rarityCuePattern.hasMatch(rawText);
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

    return (
      text: working,
      fusedRegulationMark: fusedReg,
      hasRarityCue: hasRarityCue,
    );
  }

  static bool _hasBottomBarCue(
    String originalSegment, {
    required bool hasFusedReg,
    required bool hasRarityCue,
  }) {
    if (hasRarityCue || hasFusedReg) {
      return true;
    }
    if (_illusCuePattern.hasMatch(originalSegment) ||
        _langCuePattern.hasMatch(originalSegment) ||
        _regCuePattern.hasMatch(originalSegment)) {
      return true;
    }
    for (final m in _setCueBeforeNumberPattern.allMatches(originalSegment)) {
      final candidate = m.group(1)!;
      if (!_nonSetCueStopwords.contains(candidate)) {
        return true;
      }
    }
    return false;
  }

  static ({String numDigits, bool repaired}) _repairFusedLeadingJunkNum(
    String numDigits,
    int den,
  ) {
    if (numDigits.length == 4 && den >= 50 && den <= 450) {
      final rawVal = int.tryParse(numDigits);
      final suffix = numDigits.substring(1);
      final suffixVal = int.tryParse(suffix);
      if ((numDigits.startsWith('0') || (rawVal != null && rawVal > den + 100)) &&
          suffixVal != null &&
          suffixVal >= 1 &&
          suffixVal <= den + 100) {
        return (numDigits: suffix, repaired: true);
      }
    }
    return (numDigits: numDigits, repaired: false);
  }

  static bool _hadOcrDigitConfusion(String rawSegment) =>
      RegExp(r'[ODQIL|SBZG]', caseSensitive: false).hasMatch(rawSegment);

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

  /// Extracts a strict Pokémon collector pattern from OCR text, with a
  /// cue-guarded slashless fallback and 4-digit fused leading-junk repair.
  ///
  /// Handles fused regulation marks (`F108/195★`, `ETG29/TG30*`), spaced
  /// slashes (`237/ 193`), subset prefix OCR repairs (`T6/1G/7G -> TG`,
  /// `6G/G6 -> GG`), and cued slashless pairs (`0108 195 * yur oppan`).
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
        final repairs = <String>[
          if (prepared.fusedRegulationMark != null) 'fused_reg_mark',
          if (rawLeftPrefix != leftPrefix ||
              (rawRightPrefix != null && rawRightPrefix != rightPrefix))
            'subset_prefix_repair',
          if (RegExp(r'\s/\s|\s/|/\s').hasMatch(galleryMatch.group(0)!))
            'spaced_slash',
          if (_hadOcrDigitConfusion(rawNum) || _hadOcrDigitConfusion(rawDen))
            'ocr_digit_repair',
        ];
        return CollectorNumberMatch(
          rawText: galleryMatch.group(0)!,
          formatted: '$leftPrefix$numDigits/$rightPrefix$denDigits',
          numerator: normalizeNumber('$leftPrefix$numDigits'),
          denominator: den,
          regulationMarkHint: prepared.fusedRegulationMark,
          repairs: List<String>.unmodifiable(repairs),
        );
      }
    }

    // 2. Standard fraction: NNN/DDD (e.g., 198/191, O25 / l98, 237/ 193)
    for (final match in _numericFractionPattern.allMatches(normalizedInput)) {
      final numRaw = match.group(1)!;
      final denRaw = match.group(2)!;
      if (!RegExp(r'\d').hasMatch(numRaw) && !RegExp(r'\d').hasMatch(denRaw)) {
        continue;
      }
      var numDigits = fixOcrDigits(numRaw);
      final denDigits = fixOcrDigits(denRaw);
      final den = int.tryParse(denDigits);
      if (numDigits.isNotEmpty && den != null && den >= 1 && den <= 450) {
        final junkRepair = _repairFusedLeadingJunkNum(numDigits, den);
        numDigits = junkRepair.numDigits;
        final numVal = int.tryParse(numDigits);
        if (numVal == null ||
            numVal < 1 ||
            numVal > 450 ||
            numVal > den + 150) {
          continue;
        }
        final repairs = <String>[
          if (prepared.fusedRegulationMark != null) 'fused_reg_mark',
          if (junkRepair.repaired) 'fused_leading_junk',
          if (RegExp(r'\s/\s|\s/|/\s').hasMatch(match.group(0)!))
            'spaced_slash',
          if (_hadOcrDigitConfusion(numRaw) || _hadOcrDigitConfusion(denRaw))
            'ocr_digit_repair',
        ];
        return CollectorNumberMatch(
          rawText: match.group(0)!,
          formatted: '$numDigits/$denDigits',
          numerator: normalizeNumber(numDigits),
          denominator: den,
          regulationMarkHint: prepared.fusedRegulationMark,
          repairs: List<String>.unmodifiable(repairs),
        );
      }
    }

    // 3. Scarlet & Violet Black Star Promos (`SVP 044`, `SVP EN 044`).
    final svpMatch = _svpPromoPattern.firstMatch(normalizedInput);
    if (svpMatch != null && RegExp(r'\d').hasMatch(svpMatch.group(1)!)) {
      final numRaw = svpMatch.group(1)!;
      final numDigits = fixOcrDigits(numRaw);
      if (numDigits.isNotEmpty) {
        final repairs = <String>[
          if (prepared.fusedRegulationMark != null) 'fused_reg_mark',
          if (_hadOcrDigitConfusion(numRaw)) 'ocr_digit_repair',
        ];
        return CollectorNumberMatch(
          rawText: svpMatch.group(0)!,
          formatted: 'SVP $numDigits',
          numerator: normalizeNumber(numDigits),
          setCodeHint: 'SVP',
          regulationMarkHint: prepared.fusedRegulationMark,
          repairs: List<String>.unmodifiable(repairs),
        );
      }
    }

    // 4. Prefixed promos (`SWSH123`, `SWSH 123`, `SM210`, `XY01`, `BW01`).
    final promoMatch = _prefixedPromoPattern.firstMatch(normalizedInput);
    if (promoMatch != null && RegExp(r'\d').hasMatch(promoMatch.group(2)!)) {
      final prefix = promoMatch.group(1)!.toUpperCase();
      final numRaw = promoMatch.group(2)!;
      final numDigits = fixOcrDigits(numRaw);
      if (numDigits.isNotEmpty) {
        final repairs = <String>[
          if (prepared.fusedRegulationMark != null) 'fused_reg_mark',
          if (_hadOcrDigitConfusion(numRaw)) 'ocr_digit_repair',
        ];
        return CollectorNumberMatch(
          rawText: promoMatch.group(0)!,
          formatted: '$prefix$numDigits',
          numerator: normalizeNumber('$prefix$numDigits'),
          regulationMarkHint: prepared.fusedRegulationMark,
          repairs: List<String>.unmodifiable(repairs),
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
        final numRaw = standaloneGallery.group(2)!;
        final numDigits = fixOcrDigits(numRaw);
        if (numDigits.isNotEmpty) {
          final repairs = <String>[
            if (_hadOcrDigitConfusion(numRaw)) 'ocr_digit_repair',
          ];
          return CollectorNumberMatch(
            rawText: standaloneGallery.group(0)!,
            formatted: '$prefix$numDigits',
            numerator: normalizeNumber('$prefix$numDigits'),
            repairs: List<String>.unmodifiable(repairs),
          );
        }
      }
    }

    // 6. Cue-guarded slashless fallback (`0108 195 *`, `F 108 195`, `G PAL EN 237 193`).
    // Evaluates line-by-line when newlines exist so cues/pairs don't leak across lines.
    for (final rawLine in rawText.split('\n')) {
      final lineTrimmed = rawLine.trim();
      if (lineTrimmed.isEmpty) {
        continue;
      }
      final linePrep = _preprocessBottomText(lineTrimmed);
      String? fusedSlashlessReg;
      final slashlessLine = linePrep.text.replaceAllMapped(
        _fusedSlashlessRegPattern,
        (m) {
          final reg = m.group(1)!.toUpperCase();
          fusedSlashlessReg ??= reg;
          final prefixSpace = m.group(0)!.startsWith(' ') ? ' ' : '';
          return '$prefixSpace$reg ';
        },
      );
      final effectiveFusedReg = linePrep.fusedRegulationMark ?? fusedSlashlessReg;
      if (!_hasBottomBarCue(
        lineTrimmed,
        hasFusedReg: effectiveFusedReg != null,
        hasRarityCue: linePrep.hasRarityCue,
      )) {
        continue;
      }

      for (final match in _slashlessFractionPattern.allMatches(slashlessLine)) {
        final before = slashlessLine.substring(0, match.start).trimRight();
        final after = slashlessLine.substring(match.end).trimLeft();
        if (_slashlessBeforeRejectPattern.hasMatch(before) ||
            _slashlessAfterRejectPattern.hasMatch(after)) {
          continue;
        }

        final numRaw = match.group(1)!;
        final denRaw = match.group(2)!;
        if (!RegExp(r'\d').hasMatch(numRaw) ||
            RegExp(r'\d').allMatches(denRaw).length < 2) {
          continue;
        }

        final denDigits = fixOcrDigits(denRaw);
        final den = int.tryParse(denDigits);
        if (den == null || den < 12 || den > 450) {
          continue;
        }

        var numDigits = fixOcrDigits(numRaw);
        final junkRepair = _repairFusedLeadingJunkNum(numDigits, den);
        numDigits = junkRepair.numDigits;
        final numVal = int.tryParse(numDigits);
        if (numVal == null || numVal < 1 || numVal > den + 100) {
          continue;
        }

        final repairs = <String>[
          if (effectiveFusedReg != null) 'fused_reg_mark',
          if (junkRepair.repaired) 'fused_leading_junk',
          'slashless_cue_fallback',
          if (_hadOcrDigitConfusion(numRaw) || _hadOcrDigitConfusion(denRaw))
            'ocr_digit_repair',
        ];
        return CollectorNumberMatch(
          rawText: match.group(0)!,
          formatted: '$numDigits/$denDigits',
          numerator: normalizeNumber(numDigits),
          denominator: den,
          regulationMarkHint: effectiveFusedReg,
          repairs: List<String>.unmodifiable(repairs),
        );
      }

      // 6b. Cue-guarded glued 6-digit split (`108195 * Vrule` -> `108/195`).
      for (final gluedMatch in _gluedSixDigitPattern.allMatches(slashlessLine)) {
        final before = slashlessLine.substring(0, gluedMatch.start).trimRight();
        final after = slashlessLine.substring(gluedMatch.end).trimLeft();
        if (_slashlessBeforeRejectPattern.hasMatch(before) ||
            _slashlessAfterRejectPattern.hasMatch(after)) {
          continue;
        }
        final raw6 = gluedMatch.group(1)!;
        if (RegExp(r'\d').allMatches(raw6).length < 4) {
          continue;
        }
        final digits6 = fixOcrDigits(raw6);
        if (digits6.length != 6) {
          continue;
        }
        final numDigits = digits6.substring(0, 3);
        final denDigits = digits6.substring(3, 6);
        if (denDigits.startsWith('0')) {
          continue;
        }
        final den = int.tryParse(denDigits);
        final numVal = int.tryParse(numDigits);
        if (den == null ||
            den < 100 ||
            den > 450 ||
            numVal == null ||
            numVal < 1 ||
            numVal > den + 100) {
          continue;
        }

        final repairs = <String>[
          if (effectiveFusedReg != null) 'fused_reg_mark',
          'glued_six_digit_split',
          if (_hadOcrDigitConfusion(raw6)) 'ocr_digit_repair',
        ];
        return CollectorNumberMatch(
          rawText: gluedMatch.group(0)!,
          formatted: '$numDigits/$denDigits',
          numerator: normalizeNumber(numDigits),
          denominator: den,
          regulationMarkHint: effectiveFusedReg,
          repairs: List<String>.unmodifiable(repairs),
        );
      }
    }

    return null;
  }

  static ({String code, bool strippedEnSuffix})? _normalizeSetCodeCandidate(
    String rawToken, {
    required bool hasLangOrRegAnchor,
  }) {
    final token = rawToken.toUpperCase();
    var code = token;
    var strippedEnSuffix = false;

    if (RegExp(r'^[A-Z]{3}(?:M|N)$').hasMatch(token)) {
      code = token.substring(0, 3);
      strippedEnSuffix = true;
    } else if (RegExp(r'^[A-Z]{3}(?:EN|EM)$').hasMatch(token)) {
      code = token.substring(0, 3);
      strippedEnSuffix = true;
    }

    if (_nonSetCueStopwords.contains(code)) {
      return null;
    }
    if (!RegExp(r'[A-Z]').hasMatch(code)) {
      return null;
    }
    if (code.length < 2 || code.length > 4) {
      return null;
    }
    if (code.length == 2 && !hasLangOrRegAnchor) {
      return null;
    }
    if (!hasLangOrRegAnchor && code.length == 4 && !RegExp(r'\d').hasMatch(code)) {
      return null;
    }
    return (code: code, strippedEnSuffix: strippedEnSuffix);
  }

  /// Extracts `setCode` from a graded slab label line (only when anchored to `EN`/`JP`).
  static String? parseSlabSetCode(String rawText) {
    final upper = rawText.replaceAll(RegExp(r'\s+'), ' ').toUpperCase().trim();
    if (upper.isEmpty) {
      return null;
    }
    for (final m in _setWithLangPattern.allMatches(upper)) {
      final candidate = _normalizeSetCodeCandidate(
        m.group(1)!,
        hasLangOrRegAnchor: true,
      );
      if (candidate != null && !const {'PM', 'NO', 'ED'}.contains(candidate.code)) {
        return candidate.code;
      }
    }
    return null;
  }

  /// Extracts anchored `setCode` (including `[D-J] <SET>` / `<SET> EN|JP`,
  /// `PALM -> PAL`) and `regulationMark` (`D`-`J` near set/number) from bottom OCR.
  ///
  /// Rejects rule-box/artist stopwords and avoids floating `[D-J]` inventions.
  static BottomMetadataMatch parseBottomMetadata(String rawText) {
    if (rawText.trim().isEmpty) {
      return const BottomMetadataMatch();
    }

    String? setCode;
    String? regMark;
    final repairs = <String>[];

    for (final rawLine in rawText.split('\n')) {
      final lineTrimmed = rawLine.trim();
      if (lineTrimmed.isEmpty) {
        continue;
      }
      final prepared = _preprocessBottomText(lineTrimmed);
      final upper = prepared.text.toUpperCase();
      regMark ??= prepared.fusedRegulationMark;

      if (setCode == null) {
        for (final match in _regAndSetCodePattern.allMatches(upper)) {
          final tail = upper.substring(match.end);
          final hasLang = RegExp(r'^\s+(?:EN|JP)\b').hasMatch(tail);
          final candidate = _normalizeSetCodeCandidate(
            match.group(2)!,
            hasLangOrRegAnchor: hasLang,
          );
          if (candidate != null) {
            final rawReg = match.group(1)!;
            final inferredG = rawReg == 'C' || rawReg == '6';
            if (regMark == null) {
              regMark = inferredG ? 'G' : rawReg;
              if (inferredG && !repairs.contains('inferred_reg_mark_g')) {
                repairs.add('inferred_reg_mark_g');
              }
            }
            setCode = candidate.code;
            if (candidate.strippedEnSuffix &&
                !repairs.contains('set_code_en_suffix_strip')) {
              repairs.add('set_code_en_suffix_strip');
            }
            break;
          }
        }
      }

      if (setCode == null) {
        for (final match in _setWithLangPattern.allMatches(upper)) {
          final candidate = _normalizeSetCodeCandidate(
            match.group(1)!,
            hasLangOrRegAnchor: true,
          );
          if (candidate != null) {
            setCode = candidate.code;
            if (candidate.strippedEnSuffix &&
                !repairs.contains('set_code_en_suffix_strip')) {
              repairs.add('set_code_en_suffix_strip');
            }
            break;
          }
        }
      }

      if (setCode == null) {
        for (final match in _setBeforeNumberPattern.allMatches(upper)) {
          final prefixBefore = upper.substring(0, match.start);
          if (_illusCuePattern.hasMatch(prefixBefore)) {
            continue;
          }
          final candidate = _normalizeSetCodeCandidate(
            match.group(1)!,
            hasLangOrRegAnchor: false,
          );
          if (candidate != null) {
            setCode = candidate.code;
            if (candidate.strippedEnSuffix &&
                !repairs.contains('set_code_en_suffix_strip')) {
              repairs.add('set_code_en_suffix_strip');
            }
            break;
          }
        }
      }

      if (regMark == null) {
        final regMatch = _regBeforeNumberPattern.firstMatch(upper);
        if (regMatch != null) {
          regMark = regMatch.group(1);
        }
      }
    }

    return BottomMetadataMatch(
      setCode: setCode,
      regulationMark: regMark,
      repairs: List<String>.unmodifiable(repairs),
    );
  }
}
