import '../../../../core/utils/card_text_normalizer.dart';
import '../entities/ocr_text_block.dart';
import '../entities/parsed_ocr_data.dart';
import 'collector_number_parser.dart';

class SlabLabelParser {
  const SlabLabelParser._();

  static final RegExp _graderPattern = RegExp(
    r'\b(PSA|CGC|BGS|BECKETT|SGC|TAG)\b',
    caseSensitive: false,
  );

  static final RegExp _gradePattern = RegExp(
    r'\b(GEM\s*(?:MT|MINT)\s*(?:10|9\.5)|PRISTINE\s*10|BLACK\s*LABEL\s*10|MINT\+?\s*9(?:\.5)?|NM-?MT\+?\s*8(?:\.5)?|NM\s*7|EX-?MT\s*6|(?:10|9\.5|9|8\.5|8|7\.5|7|6\.5|6|5\.5|5|4\.5|4|3\.5|3|2\.5|2|1\.5|1))\b',
    caseSensitive: false,
  );

  static final RegExp _yearPattern = RegExp(r'\b(199[6-9]|20[0-3][0-9])\b');

  static final RegExp _hashNumberPattern = RegExp(
    r'#\s*([A-Z]{0,4}[0-9ODQIL|SBZG]{1,4})\b',
    caseSensitive: false,
  );

  static final RegExp _certOcrPattern = RegExp(r'\b(\d{7,12})\b');
  static final RegExp _barcodeUrlCertPattern = RegExp(r'/(\d{6,12})/?$');

  static final RegExp _setKeywordPattern = RegExp(
    r'\b(POKEMON|ENGLISH|JAPANESE|P\.M\.|SV|SWSH|SM|XY|BW|BASE|JUNGLE|FOSSIL|NEO|PROMO)\b',
    caseSensitive: false,
  );

  /// Parses graded slab OCR blocks using spatial label zones plus optional barcode.
  ///
  /// - Closed-set grader (`PSA`, `CGC`, `BGS`, `SGC`, `TAG`)
  /// - Right zone (`left >= 0.65`) for grade
  /// - Left zone (`left < 0.70`) top-to-bottom for `releaseYear`, `setLine`,
  ///   `cardName`, and `cardNumber`
  /// - Barcode/QR `certNumber` always takes precedence over OCR cert numbers.
  static SlabLabelData parseBlocks(
    List<OcrTextBlock> blocks, {
    String? barcodeValue,
  }) {
    if (blocks.isEmpty && (barcodeValue == null || barcodeValue.trim().isEmpty)) {
      return const SlabLabelData();
    }

    final sortedBlocks = [...blocks]..sort((a, b) {
        final topDiff = a.top.compareTo(b.top);
        return topDiff != 0 ? topDiff : a.left.compareTo(b.left);
      });

    final fullText = sortedBlocks.map((b) => b.text).join('\n');

    // 1. Grader
    String? grader;
    final graderMatch = _graderPattern.firstMatch(fullText);
    if (graderMatch != null) {
      final token = graderMatch.group(1)!.toUpperCase();
      grader = token == 'BECKETT' ? 'BGS' : token;
    }

    // 2. Cert number (barcode always wins over OCR)
    final barcodeCert = _extractCertFromBarcode(barcodeValue);
    final certFromBarcode = barcodeCert != null;
    var certNumber = barcodeCert;
    if (certNumber == null) {
      final certMatch = _certOcrPattern.firstMatch(fullText);
      certNumber = certMatch?.group(1);
    }

    // 3. Right zone (`left >= 0.65`) for Grade, with fallback to fullText
    final rightBlocks =
        sortedBlocks.where((b) => b.left >= 0.65).toList(growable: false);
    final rightText = rightBlocks.map((b) => b.text).join(' ');
    var grade = _extractGrade(rightText, certNumber: certNumber);
    grade ??= _extractGrade(fullText, certNumber: certNumber);

    // 4. Left zone (`left < 0.70`) top-to-bottom for year, setLine, cardName, cardNumber
    final leftBlocks =
        sortedBlocks.where((b) => b.left < 0.70).toList(growable: false);
    final leftSource = leftBlocks.isNotEmpty ? leftBlocks : sortedBlocks;
    final leftText = leftSource.map((b) => b.text).join('\n');

    final yearMatch = _yearPattern.firstMatch(leftText) ??
        _yearPattern.firstMatch(fullText);
    final releaseYear =
        yearMatch != null ? int.tryParse(yearMatch.group(1)!) : null;

    var collectorNumber = CollectorNumberParser.parse(
      leftText,
      allowStandaloneGallery: true,
    );
    collectorNumber ??= _parseHashCollectorNumber(leftText) ??
        CollectorNumberParser.parse(fullText, allowStandaloneGallery: true) ??
        _parseHashCollectorNumber(fullText);

    String? setLine;
    String? cardName;

    for (final block in leftSource) {
      final line = block.text.trim();
      if (line.isEmpty) {
        continue;
      }
      if (_isPureGraderOrCertOrGrade(line, grader: grader, certNumber: certNumber, grade: grade)) {
        continue;
      }

      if (setLine == null &&
          (_yearPattern.hasMatch(line) || _setKeywordPattern.hasMatch(line))) {
        setLine = line;
        continue;
      }

      final cleanedCandidate = _cleanCardNameLine(
        line,
        collectorNumber: collectorNumber,
        grader: grader,
        certNumber: certNumber,
        grade: grade,
      );
      if (cleanedCandidate != null && cardName == null) {
        cardName = cleanedCandidate;
      }
    }

    final setCode = CollectorNumberParser.parseSlabSetCode(setLine ?? leftText);

    return SlabLabelData(
      grader: grader,
      certNumber: certNumber,
      certFromBarcode: certFromBarcode,
      grade: grade,
      releaseYear: releaseYear,
      setLine: setLine,
      setCode: setCode,
      cardName: cardName,
      collectorNumber: collectorNumber,
    );
  }

  static String? _extractGrade(String text, {String? certNumber}) {
    if (text.trim().isEmpty) {
      return null;
    }
    var scrubbed = text
        .replaceAll(_certOcrPattern, ' ')
        .replaceAll(_yearPattern, ' ')
        .replaceAll(_hashNumberPattern, ' ')
        .replaceAll(RegExp(r'\b\d{1,4}\s*/\s*\d{1,4}\b'), ' ');
    if (certNumber != null) {
      scrubbed = scrubbed.replaceAll(certNumber, ' ');
    }
    final match = _gradePattern.firstMatch(scrubbed);
    if (match == null) {
      return null;
    }
    return match.group(1)!.toUpperCase().replaceAll(RegExp(r'\s+'), ' ');
  }

  static CollectorNumberMatch? _parseHashCollectorNumber(String text) {
    final hashMatch = _hashNumberPattern.firstMatch(text);
    if (hashMatch == null) {
      return null;
    }
    final raw = hashMatch.group(1)!;
    final alphaMatch =
        RegExp(r'^([A-Z]+)(.+)$', caseSensitive: false).firstMatch(raw);
    if (alphaMatch != null) {
      final prefix = alphaMatch.group(1)!.toUpperCase();
      final digits = CollectorNumberParser.fixOcrDigits(alphaMatch.group(2)!);
      if (digits.isNotEmpty) {
        return CollectorNumberMatch(
          rawText: hashMatch.group(0)!,
          formatted: '$prefix$digits',
          numerator: normalizeNumber('$prefix$digits'),
        );
      }
      return null;
    }

    final digits = CollectorNumberParser.fixOcrDigits(raw);
    if (digits.isNotEmpty) {
      return CollectorNumberMatch(
        rawText: hashMatch.group(0)!,
        formatted: digits,
        numerator: normalizeNumber(digits),
      );
    }
    return null;
  }

  static bool _isPureGraderOrCertOrGrade(
    String line, {
    String? grader,
    String? certNumber,
    String? grade,
  }) {
    final upper = line.toUpperCase().trim();
    if (grader != null && upper == grader) {
      return true;
    }
    if (certNumber != null && upper == certNumber) {
      return true;
    }
    if (grade != null && upper == grade) {
      return true;
    }
    return RegExp(r'^\d{7,12}$').hasMatch(upper);
  }

  static String? _cleanCardNameLine(
    String line, {
    CollectorNumberMatch? collectorNumber,
    String? grader,
    String? certNumber,
    String? grade,
  }) {
    var cleaned = line;
    if (collectorNumber != null) {
      cleaned = cleaned.replaceAll(collectorNumber.rawText, ' ');
    }
    cleaned = cleaned.replaceAll(_hashNumberPattern, ' ');
    cleaned = cleaned.replaceAll(_yearPattern, ' ');
    if (certNumber != null) {
      cleaned = cleaned.replaceAll(certNumber, ' ');
    }
    if (grader != null) {
      cleaned = cleaned.replaceAll(RegExp('\\b$grader\\b', caseSensitive: false), ' ');
    }
    if (grade != null) {
      cleaned = cleaned.replaceAll(RegExp(RegExp.escape(grade), caseSensitive: false), ' ');
    }
    cleaned = cleaned.replaceAll(RegExp(r'\s+'), ' ').trim();
    if (cleaned.length < 2 || RegExp(r'^\d+$').hasMatch(cleaned)) {
      return null;
    }
    return cleaned;
  }

  static String? _extractCertFromBarcode(String? barcodeValue) {
    if (barcodeValue == null) {
      return null;
    }
    final trimmed = barcodeValue.trim();
    if (trimmed.isEmpty) {
      return null;
    }
    final urlMatch = _barcodeUrlCertPattern.firstMatch(trimmed);
    if (urlMatch != null) {
      return urlMatch.group(1);
    }
    return trimmed;
  }
}
