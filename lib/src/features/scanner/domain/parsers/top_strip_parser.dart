import 'dart:math' as math;

import '../entities/ocr_text_block.dart';
import '../entities/parsed_ocr_data.dart';
import 'hp_parser.dart';

class TopStripParser {
  const TopStripParser._();

  static final RegExp _exactIgnoredKeywords = RegExp(
    r'^(?:BASIC|STAGE\s*[12]|VSTAR|VMAX|RESTORED|MEGA|TAG\s*TEAM|LV\.?\s*X|BREAK|TRAINER|SUPPORTER|ITEM|STADIUM|POK[EÉ]MON\s*TOOL|ACE\s*SPEC|ANCIENT|FUTURE|TERA|(?:BASIC|SPECIAL)?\s*ENERGY|EVOLVES\s+FROM\b.*)$',
    caseSensitive: false,
  );

  static final RegExp _cardTypeSuffixPattern = RegExp(
    r'(?:(?:\s|-)(?:VMAX|VSTAR|V|EX|ex|GX|BREAK)|LV\.?\s*X)\s*$',
  );

  static final RegExp _strayLeadingCharAfterBadgePattern = RegExp(
    r'^([A-Z])\s+(?=[A-Za-z]{3,})',
  );

  static final RegExp _fusedExVariantsPattern = RegExp(
    r'^(.+?[a-z]{3,})(?:CX|@X|€X|eX|EX)$',
  );

  static final RegExp _fusedSingleXPattern = RegExp(
    r'^(.+?[a-z]{3,})X$',
  );

  static final RegExp _fusedUpperSuffixPattern = RegExp(
    r'^(.+?[a-z]{3,})(VMAX|VSTAR|V)$',
  );

  static final RegExp _fusedGxPattern = RegExp(
    r'^(.+?[a-z]{3,})(GX)$',
  );

  // Rule-box suffix inference patterns ordered from highest specificity to lowest.
  static final RegExp _vstarRulePattern = RegExp(
    r'\bVSTAR\s*ru[l1i]e\b',
    caseSensitive: false,
  );
  static final RegExp _vmaxRulePattern = RegExp(
    r'\bVMAX\s*ru[l1i]e\b',
    caseSensitive: false,
  );
  static final RegExp _tagTeamRulePattern = RegExp(
    r'\bTAG\s*TEAM\s*ru[l1i]e\b',
    caseSensitive: false,
  );
  static final RegExp _oldExHyphenRulePattern = RegExp(
    r'Pok[eé]m[oa]n-EX\s+ru[l1i]e\b',
  );
  static final RegExp _modernExRulePattern = RegExp(
    r'(?:Pok[eé]m[oa]n\s+|(?:\s|^|\b))(?:ex|eX|EX|CX|@X|€X)\s*ru[l1i]e\b',
  );
  static final RegExp _vRulePattern = RegExp(
    r'(?:^|[\s\*])V\s*ru[l1i]e\b',
  );

  static final RegExp _knockedOutSentencePattern = RegExp(
    r'When\s+(?:your|yur)\s+P[oe]k[eé]m[oa]n(?:-EX|(?:\s+)(VSTAR|VMAX|EX|eX|ex|CX|@X|€X|V))\s*(?:is|&)\s+\S*(?:nocked|ocked|acked|KO)',
  );

  /// Returns whether [name] already ends with a Pokémon card-type suffix.
  static bool hasCardTypeSuffix(String name) =>
      _cardTypeSuffixPattern.hasMatch(name.trim());

  /// Infers a missing card-type suffix (` V`, ` VMAX`, ` VSTAR`, ` ex`, `-EX`, `-GX`)
  /// from Raw bottom-pass OCR texts when a rule-box label or Knocked Out clause is found.
  ///
  /// Returns `null` if [cardName] already has a suffix or no rule text matches.
  static ({String name, String suffix, String repair})? inferSuffixFromBottomTexts(
    String cardName,
    Iterable<String> bottomTexts,
  ) {
    final trimmedName = cardName.trim();
    if (trimmedName.isEmpty || hasCardTypeSuffix(trimmedName)) {
      return null;
    }

    for (final rawText in bottomTexts) {
      final text = rawText.replaceAll(RegExp(r'\s+'), ' ').trim();
      if (text.isEmpty) {
        continue;
      }

      if (_vstarRulePattern.hasMatch(text)) {
        return (
          name: '$trimmedName VSTAR',
          suffix: 'VSTAR',
          repair: 'inferred_rule_suffix:VSTAR',
        );
      }
      if (_vmaxRulePattern.hasMatch(text)) {
        return (
          name: '$trimmedName VMAX',
          suffix: 'VMAX',
          repair: 'inferred_rule_suffix:VMAX',
        );
      }
      if (_tagTeamRulePattern.hasMatch(text)) {
        return (
          name: '$trimmedName-GX',
          suffix: '-GX',
          repair: 'inferred_rule_suffix:-GX',
        );
      }
      if (_oldExHyphenRulePattern.hasMatch(text)) {
        return (
          name: '$trimmedName-EX',
          suffix: '-EX',
          repair: 'inferred_rule_suffix:-EX',
        );
      }
      if (_modernExRulePattern.hasMatch(text)) {
        return (
          name: '$trimmedName ex',
          suffix: 'ex',
          repair: 'inferred_rule_suffix:ex',
        );
      }
      if (_vRulePattern.hasMatch(text)) {
        return (
          name: '$trimmedName V',
          suffix: 'V',
          repair: 'inferred_rule_suffix:V',
        );
      }

      final knockedMatch = _knockedOutSentencePattern.firstMatch(text);
      if (knockedMatch != null) {
        final rawType = knockedMatch.group(1);
        if (rawType == null) {
          return (
            name: '$trimmedName-EX',
            suffix: '-EX',
            repair: 'inferred_rule_suffix:-EX',
          );
        }
        if (rawType == 'VSTAR' || rawType == 'VMAX' || rawType == 'V') {
          return (
            name: '$trimmedName $rawType',
            suffix: rawType,
            repair: 'inferred_rule_suffix:$rawType',
          );
        }
        return (
          name: '$trimmedName ex',
          suffix: 'ex',
          repair: 'inferred_rule_suffix:ex',
        );
      }
    }

    return null;
  }

  /// Parses `topStrip` OCR blocks using spatial partitioning plus fuzzy
  /// header filtering, bare trailing HP extraction, and suffix normalization.
  static TopStripData parse(List<OcrTextBlock> blocks) {
    if (blocks.isEmpty) {
      return const TopStripData();
    }

    final sortedBlocks = [...blocks]..sort((a, b) {
        final topDiff = a.top.compareTo(b.top);
        return topDiff != 0 ? topDiff : a.left.compareTo(b.left);
      });

    final nameCandidates = <OcrTextBlock>[];
    final hpCandidates = <OcrTextBlock>[];

    for (final block in sortedBlocks) {
      final text = block.text.trim();
      if (text.isEmpty) {
        continue;
      }
      if (block.left < 0.70) {
        nameCandidates.add(block);
      }
      if (block.left >= 0.65) {
        hpCandidates.add(block);
      }
    }

    final repairs = <String>[];
    void addRepairs(Iterable<String> items) {
      for (final item in items) {
        if (!repairs.contains(item)) {
          repairs.add(item);
        }
      }
    }

    // 1. Extract HP prioritizing the right-side zone (`left >= 0.65`).
    int? hp;
    if (hpCandidates.isNotEmpty) {
      final rightText = hpCandidates.map((b) => b.text).join(' ');
      final parsedRight = HpParser.parseWithRepairs(
        rightText,
        allowBareNumber: true,
      );
      hp = parsedRight.hp;
      addRepairs(parsedRight.repairs);
    }
    if (hp == null) {
      final allText = sortedBlocks.map((b) => b.text).join(' ');
      final parsedExplicit = HpParser.parseWithRepairs(allText);
      hp = parsedExplicit.hp;
      addRepairs(parsedExplicit.repairs);
    }

    // 2. Pre-detect TAG TEAM badge anywhere in the left/top zone because
    //    it often sits below the card name line (`top=0.67` > `top=0.38`).
    var hasTagTeamBadge = false;
    for (final block in nameCandidates) {
      final normalized = block.text.replaceAll(RegExp(r'\s+'), ' ').trim();
      if (_isTagTeamBadge(normalized)) {
        hasTagTeamBadge = true;
        break;
      }
    }

    // 3. Scan name candidates in reading order so stage badges stay paired with
    //    their following name block (`8ASI` -> `C SkuntankV`) and ignore headers.
    OcrTextBlock? bestNameBlock;
    String? bestCleanedName;
    var prevWasStageBadge = false;

    for (final block in nameCandidates) {
      final rawText = block.text.replaceAll(RegExp(r'\s+'), ' ').trim();
      if (rawText.isEmpty) {
        continue;
      }

      if (_isTagTeamBadge(rawText)) {
        prevWasStageBadge = false;
        continue;
      }

      if (_isFuzzyStageBadge(rawText)) {
        prevWasStageBadge = true;
        continue;
      }

      if (_isIgnoredHeaderBlock(rawText)) {
        prevWasStageBadge = false;
        continue;
      }

      // Skip right-side HP blocks that overlap the `0.65..0.70` boundary
      // (`WP 280 4` at `left=0.67`), which would otherwise outscore the name on height.
      if (block.left >= 0.60 &&
          HpParser.parse(rawText, allowBareNumber: true) != null) {
        final stripped = HpParser.stripAndParseTrailingHp(rawText);
        if (stripped.cleanedText.isEmpty ||
            !RegExp(r'[A-Za-z]{3,}').hasMatch(stripped.cleanedText)) {
          prevWasStageBadge = false;
          continue;
        }
      }

      final strippedHp = HpParser.stripAndParseTrailingHp(rawText);
      if (hp == null && strippedHp.hp != null) {
        hp = strippedHp.hp;
        addRepairs(strippedHp.repairs);
      }

      var cleaned = strippedHp.cleanedText;
      if (cleaned.isEmpty) {
        prevWasStageBadge = false;
        continue;
      }

      final prefixStripped = _stripSameBlockStagePrefix(cleaned);
      if (prefixStripped != null) {
        cleaned = prefixStripped;
        addRepairs(const ['stripped_stage_prefix']);
      } else if (prevWasStageBadge) {
        final tailMatch =
            _strayLeadingCharAfterBadgePattern.firstMatch(cleaned);
        if (tailMatch != null && tailMatch.group(1) != 'M') {
          cleaned = cleaned.substring(tailMatch.end).trim();
          addRepairs(const ['stripped_stage_tail_char']);
        }
      }

      prevWasStageBadge = false;

      if (cleaned.isEmpty ||
          _isIgnoredHeaderBlock(cleaned) ||
          _isFuzzyStageBadge(cleaned) ||
          RegExp(r'^\d+$').hasMatch(cleaned)) {
        continue;
      }

      final normalized = _normalizeCardName(
        cleaned,
        addRepairs,
        isTagTeam: hasTagTeamBadge,
      );
      if (normalized.isEmpty || RegExp(r'^\d+$').hasMatch(normalized)) {
        continue;
      }

      if (bestNameBlock == null || block.height > bestNameBlock.height) {
        bestNameBlock = block;
        bestCleanedName = normalized;
      }
    }

    if (bestCleanedName != null &&
        hasTagTeamBadge &&
        RegExp(r'\S\s+&\s+\S').hasMatch(bestCleanedName) &&
        !hasCardTypeSuffix(bestCleanedName)) {
      bestCleanedName = '$bestCleanedName-GX';
      addRepairs(const ['inferred_tag_team_gx']);
    }

    return TopStripData(
      cardName: bestCleanedName,
      hp: hp,
      repairs: List<String>.unmodifiable(repairs),
    );
  }

  static String _stripEdgePunctuation(String token) =>
      token.replaceAll(RegExp(r'^[^\w|]+|[^\w|]+$'), '');

  static String _ocrLettersUpper(String token) => token
      .toUpperCase()
      .replaceAll('8', 'B')
      .replaceAll('5', 'S')
      .replaceAll('4', 'A')
      .replaceAll('3', 'E')
      .replaceAll('0', 'O')
      .replaceAll('6', 'G');

  static bool _isBasicLikeToken(String rawToken) {
    final cleaned = _stripEdgePunctuation(rawToken);
    if (cleaned.length < 4 || cleaned.length > 6) {
      return false;
    }
    final upper = _ocrLettersUpper(cleaned);
    if (upper == 'BASIC' || upper == 'BASI') {
      return true;
    }
    if (cleaned.length > 5 && upper != 'BASIC') {
      return false;
    }
    return _levenshtein(upper, 'BASIC') <= 2;
  }

  static bool _isStageStemToken(String rawToken) {
    final cleaned = _stripEdgePunctuation(rawToken);
    if (cleaned.length < 4 || cleaned.length > 6) {
      return false;
    }
    final upper = _ocrLettersUpper(cleaned);
    return _levenshtein(upper, 'STAGE') <= 1;
  }

  static bool _isStageWithLevelToken(String rawToken) {
    final cleaned = _stripEdgePunctuation(rawToken);
    if (cleaned.length >= 5 && cleaned.length <= 7) {
      final last = cleaned[cleaned.length - 1];
      final prefix = cleaned.substring(0, cleaned.length - 1);
      if (last == '1' ||
          last == '2' ||
          last == 'I' ||
          last == 'l' ||
          last == '|') {
        if (_isStageStemToken(prefix)) {
          return true;
        }
      } else if ((last == 'D' || last == 'U') &&
          cleaned.length == 6 &&
          _ocrLettersUpper(prefix).startsWith('ST') &&
          _isStageStemToken(prefix)) {
        return true;
      }
    }
    return false;
  }

  static bool _isTagTeamBadge(String rawText) {
    final words = rawText
        .split(RegExp(r'\s+'))
        .map((w) => _stripEdgePunctuation(w).toUpperCase())
        .where((w) => w.isNotEmpty)
        .toList(growable: false);
    return words.length == 2 &&
        _levenshtein(_ocrLettersUpper(words[0]), 'TAG') <= 1 &&
        _levenshtein(_ocrLettersUpper(words[1]), 'TEAM') <= 1;
  }

  static bool _isFuzzyStageBadge(String rawText) {
    final words = rawText
        .split(RegExp(r'\s+'))
        .where((w) => w.isNotEmpty)
        .toList(growable: false);
    if (words.isEmpty || words.length > 2) {
      return false;
    }
    if (words.length == 1) {
      return _isBasicLikeToken(words[0]) ||
          _isStageStemToken(words[0]) ||
          _isStageWithLevelToken(words[0]);
    }
    final levelNorm = _stripEdgePunctuation(words[1])
        .toUpperCase()
        .replaceAll('I', '1')
        .replaceAll('L', '1')
        .replaceAll('|', '1')
        .replaceAll('Z', '2');
    return _isStageStemToken(words[0]) &&
        (levelNorm == '1' || levelNorm == '2');
  }

  static bool _isIgnoredHeaderBlock(String rawText) {
    if (_exactIgnoredKeywords.hasMatch(rawText)) {
      return true;
    }
    final words = rawText
        .split(RegExp(r'\s+'))
        .map((w) => _stripEdgePunctuation(w).toUpperCase())
        .where((w) => w.isNotEmpty)
        .toList(growable: false);
    if (words.length >= 2) {
      final w0 = _ocrLettersUpper(words[0]);
      final w1 = _ocrLettersUpper(words[1]);
      if (w0.length >= 5 &&
          w0.length <= 9 &&
          _levenshtein(w0, 'EVOLVES') <= 2 &&
          w1.length >= 3 &&
          w1.length <= 5 &&
          _levenshtein(w1, 'FROM') <= 1) {
        return true;
      }
    }
    return false;
  }

  static String? _stripSameBlockStagePrefix(String rawText) {
    final match = RegExp(r'^(\S+)\s+(.+)$').firstMatch(rawText);
    if (match == null) {
      return null;
    }
    final first = match.group(1)!;
    final rest = match.group(2)!.trim();
    if (rest.length < 3 || !RegExp(r'[A-Za-z]{2,}').hasMatch(rest)) {
      return null;
    }
    if (_isBasicLikeToken(first) || _isStageWithLevelToken(first)) {
      return rest;
    }
    final twoTokenMatch =
        RegExp(r'^(\S+)\s+([12Il|])\s+(.+)$').firstMatch(rawText);
    if (twoTokenMatch != null &&
        _isStageStemToken(twoTokenMatch.group(1)!) &&
        twoTokenMatch.group(3)!.trim().length >= 3) {
      return twoTokenMatch.group(3)!.trim();
    }
    return null;
  }

  static String _normalizeCardName(
    String name,
    void Function(Iterable<String>) addRepairs, {
    bool isTagTeam = false,
  }) {
    var result = name
        .replaceAll(RegExp(r'\s*&\s*'), ' & ')
        .replaceAll(RegExp(r'[\)\]\},.]+$'), '')
        .trim();

    final fixedAlolan = result.replaceAllMapped(
      RegExp(r'(^|\s)(?:lolan|Aolan)(?=[A-Z\s]|$)'),
      (m) => '${m.group(1)}Alolan ',
    );
    if (fixedAlolan != result) {
      result = fixedAlolan.replaceAll(RegExp(r'\s+'), ' ').trim();
      addRepairs(const ['alolan_ocr_repair']);
    }

    result = result.replaceAllMapped(
      RegExp(r'\b(Alolan|Galarian|Hisuian|Paldean)([A-Z][a-z]+)'),
      (m) => '${m.group(1)} ${m.group(2)}',
    );

    final exVariantMatch = _fusedExVariantsPattern.firstMatch(result);
    final singleXMatch =
        exVariantMatch == null ? _fusedSingleXPattern.firstMatch(result) : null;
    if (exVariantMatch != null) {
      result = '${exVariantMatch.group(1)!} ex';
      addRepairs(const ['fused_ex_suffix']);
    } else if (singleXMatch != null) {
      if (isTagTeam) {
        result = '${singleXMatch.group(1)!}-GX';
        addRepairs(const ['fused_card_suffix', 'inferred_tag_team_gx']);
      } else {
        result = '${singleXMatch.group(1)!} ex';
        addRepairs(const ['fused_ex_suffix']);
      }
    } else {
      final vMatch = _fusedUpperSuffixPattern.firstMatch(result);
      if (vMatch != null) {
        result = '${vMatch.group(1)!} ${vMatch.group(2)!}';
        addRepairs(const ['fused_card_suffix']);
      } else {
        final gxMatch = _fusedGxPattern.firstMatch(result);
        if (gxMatch != null) {
          result = '${gxMatch.group(1)!}-${gxMatch.group(2)!}';
          addRepairs(const ['fused_card_suffix']);
        } else {
          // Foil V + starburst holo rays sometimes OCR as a stray uppercase `K` or `S`
          // fused onto lowercase letters (e.g. `SkuntankK)` / `SkuntankS` -> `Skuntank`).
          final strayHoloSuffix = RegExp(r'^(.+?[a-z]{3,})[KS]$').firstMatch(result);
          if (strayHoloSuffix != null) {
            result = strayHoloSuffix.group(1)!;
            addRepairs(const ['stripped_holo_k_artifact']);
          }
        }
      }
    }

    return result.replaceAll(RegExp(r'\s+'), ' ').trim();
  }

  static int _levenshtein(String a, String b) {
    if (a == b) {
      return 0;
    }
    if (a.isEmpty) {
      return b.length;
    }
    if (b.isEmpty) {
      return a.length;
    }
    var prev = List<int>.generate(b.length + 1, (i) => i);
    for (var i = 0; i < a.length; i++) {
      final curr = List<int>.filled(b.length + 1, 0);
      curr[0] = i + 1;
      for (var j = 0; j < b.length; j++) {
        final cost = a.codeUnitAt(i) == b.codeUnitAt(j) ? 0 : 1;
        curr[j + 1] = math.min(
          math.min(curr[j] + 1, prev[j + 1] + 1),
          prev[j] + cost,
        );
      }
      prev = curr;
    }
    return prev[b.length];
  }
}
