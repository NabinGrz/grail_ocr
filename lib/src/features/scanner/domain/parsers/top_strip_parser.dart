import '../entities/ocr_text_block.dart';
import '../entities/parsed_ocr_data.dart';
import 'hp_parser.dart';

class TopStripParser {
  const TopStripParser._();

  static final RegExp _ignoredHeaderPattern = RegExp(
    r'^(?:BASIC|STAGE\s*[12]|VSTAR|VMAX|RESTORED|MEGA|TAG\s*TEAM|LV\.?\s*X|BREAK|EVOLVES\s+FROM\b.*)$',
    caseSensitive: false,
  );

  static final RegExp _trailingHpPattern = RegExp(
    r'\s*(?:\bHP\s*[0-9ODQIL|SBZG]{2,3}|[0-9ODQIL|SBZG]{2,3}\s*HP)\s*$',
    caseSensitive: false,
  );

  static final RegExp _leadingStagePrefixPattern = RegExp(
    r'^(?:BASIC|STAGE\s*[12]|VSTAR|VMAX|RESTORED)\s+',
    caseSensitive: false,
  );

  /// Parses `topStrip` OCR blocks using spatial partitioning:
  /// - `left < 0.70` for card name candidates (largest normalized `height`)
  /// - `left >= 0.65` for HP candidates
  static TopStripData parse(List<OcrTextBlock> blocks) {
    if (blocks.isEmpty) {
      return const TopStripData();
    }

    final nameCandidates = <OcrTextBlock>[];
    final hpCandidates = <OcrTextBlock>[];

    for (final block in blocks) {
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

    // Extract HP prioritizing the right-side zone (`left >= 0.65`).
    int? hp;
    if (hpCandidates.isNotEmpty) {
      final rightText = hpCandidates.map((b) => b.text).join(' ');
      hp = HpParser.parse(rightText, allowBareNumber: true);
    }
    if (hp == null) {
      final allText = blocks.map((b) => b.text).join(' ');
      hp = HpParser.parse(allText);
    }

    // Extract card name by ignoring stage/evolution headers and picking the
    // candidate block with the largest normalized bounding-box height.
    OcrTextBlock? bestNameBlock;
    String? bestCleanedName;

    for (final block in nameCandidates) {
      final cleaned = _cleanNameText(block.text);
      if (cleaned == null) {
        continue;
      }
      if (bestNameBlock == null || block.height > bestNameBlock.height) {
        bestNameBlock = block;
        bestCleanedName = cleaned;
      }
    }

    return TopStripData(
      cardName: bestCleanedName,
      hp: hp,
    );
  }

  static String? _cleanNameText(String raw) {
    var text = raw.replaceAll(RegExp(r'\s+'), ' ').trim();
    if (text.isEmpty || _ignoredHeaderPattern.hasMatch(text)) {
      return null;
    }
    text = text.replaceAll(_trailingHpPattern, '').trim();
    text = text.replaceFirst(_leadingStagePrefixPattern, '').trim();
    if (text.isEmpty || _ignoredHeaderPattern.hasMatch(text)) {
      return null;
    }
    // Reject pure numeric tokens (e.g., stray HP digits)
    if (RegExp(r'^\d+$').hasMatch(text)) {
      return null;
    }
    return text;
  }
}
