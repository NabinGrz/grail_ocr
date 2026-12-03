class CollectorNumberMatch {
  const CollectorNumberMatch({
    required this.rawText,
    required this.formatted,
    required this.numerator,
    this.denominator,
    this.setCodeHint,
    this.regulationMarkHint,
    this.repairs = const [],
  });

  final String rawText;
  final String formatted;
  final String numerator;
  final int? denominator;
  final String? setCodeHint;
  final String? regulationMarkHint;
  final List<String> repairs;
}

class TopStripData {
  const TopStripData({
    this.cardName,
    this.hp,
    this.repairs = const [],
  });

  final String? cardName;
  final int? hp;
  final List<String> repairs;
}

class SlabLabelData {
  const SlabLabelData({
    this.grader,
    this.certNumber,
    this.certFromBarcode = false,
    this.grade,
    this.releaseYear,
    this.setLine,
    this.setCode,
    this.cardName,
    this.collectorNumber,
  });

  final String? grader;
  final String? certNumber;
  final bool certFromBarcode;
  final String? grade;
  final int? releaseYear;
  final String? setLine;
  final String? setCode;
  final String? cardName;
  final CollectorNumberMatch? collectorNumber;
}
