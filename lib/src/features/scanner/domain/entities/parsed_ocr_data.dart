class CollectorNumberMatch {
  const CollectorNumberMatch({
    required this.rawText,
    required this.formatted,
    required this.numerator,
    this.denominator,
    this.setCodeHint,
    this.regulationMarkHint,
  });

  final String rawText;
  final String formatted;
  final String numerator;
  final int? denominator;
  final String? setCodeHint;
  final String? regulationMarkHint;
}

class TopStripData {
  const TopStripData({
    this.cardName,
    this.hp,
  });

  final String? cardName;
  final int? hp;
}

class SlabLabelData {
  const SlabLabelData({
    this.grader,
    this.certNumber,
    this.certFromBarcode = false,
    this.grade,
    this.releaseYear,
    this.setLine,
    this.cardName,
    this.collectorNumber,
  });

  final String? grader;
  final String? certNumber;
  final bool certFromBarcode;
  final String? grade;
  final int? releaseYear;
  final String? setLine;
  final String? cardName;
  final CollectorNumberMatch? collectorNumber;
}
