import 'scan_mode.dart';

class ExtractedField<T> {
  const ExtractedField({
    this.value,
    this.votes = 0,
    this.alternates = const [],
  });

  final T? value;
  final int votes;
  final List<T> alternates;

  bool get hasValue => value != null;

  Map<String, Object?> toJson() => {
        'value': value,
        'votes': votes,
        'alternates': alternates,
      };
}

class CaptureMetrics {
  const CaptureMetrics({
    required this.framesEvaluated,
    required this.sharpnessScore,
    required this.glareRatio,
  });

  final int framesEvaluated;
  final double sharpnessScore;
  final double glareRatio;

  Map<String, Object?> toJson() => {
        'framesEvaluated': framesEvaluated,
        'sharpnessScore': double.parse(sharpnessScore.toStringAsFixed(2)),
        'glareRatio': double.parse(glareRatio.toStringAsFixed(4)),
      };
}

class ExtractedFieldsPayload {
  const ExtractedFieldsPayload({
    this.cardName = const ExtractedField<String>(),
    this.collectorNumber = const ExtractedField<String>(),
    this.setCode = const ExtractedField<String>(),
    this.regulationMark = const ExtractedField<String>(),
    this.hp = const ExtractedField<int>(),
  });

  final ExtractedField<String> cardName;
  final ExtractedField<String> collectorNumber;
  final ExtractedField<String> setCode;
  final ExtractedField<String> regulationMark;
  final ExtractedField<int> hp;

  Map<String, Object?> toJson() => {
        'cardName': cardName.toJson(),
        'collectorNumber': collectorNumber.toJson(),
        'setCode': setCode.toJson(),
        'regulationMark': regulationMark.toJson(),
        'hp': hp.toJson(),
      };
}

class GradedExtractionData {
  const GradedExtractionData({
    this.grader = const ExtractedField<String>(),
    this.grade = const ExtractedField<String>(),
    this.certNumber = const ExtractedField<String>(),
    this.certFromBarcode = false,
    this.releaseYear,
    this.setLine,
  });

  final ExtractedField<String> grader;
  final ExtractedField<String> grade;
  final ExtractedField<String> certNumber;
  final bool certFromBarcode;
  final int? releaseYear;
  final String? setLine;

  Map<String, Object?> toJson() => {
        'grader': grader.toJson(),
        'grade': grade.toJson(),
        'certNumber': certNumber.toJson(),
        'certSource': certFromBarcode ? 'barcode' : 'ocr',
        'releaseYear': releaseYear,
        'setLine': setLine,
      };
}

class ExtractedCardData {
  const ExtractedCardData({
    required this.mode,
    required this.readyForValidation,
    required this.captureMetrics,
    required this.extracted,
    this.graded,
    this.rawLines = const [],
    this.croppedCardJpegPath,
  });

  final ScanMode mode;
  final bool readyForValidation;
  final CaptureMetrics captureMetrics;
  final ExtractedFieldsPayload extracted;
  final GradedExtractionData? graded;
  final List<String> rawLines;
  final String? croppedCardJpegPath;

  ExtractedCardData copyWith({
    String? croppedCardJpegPath,
  }) {
    return ExtractedCardData(
      mode: mode,
      readyForValidation: readyForValidation,
      captureMetrics: captureMetrics,
      extracted: extracted,
      graded: graded,
      rawLines: rawLines,
      croppedCardJpegPath: croppedCardJpegPath ?? this.croppedCardJpegPath,
    );
  }

  Map<String, Object?> toJson() => {
        'mode': mode.name,
        'readyForValidation': readyForValidation,
        'captureMetrics': captureMetrics.toJson(),
        'extracted': extracted.toJson(),
        'graded': graded?.toJson(),
        'rawLines': rawLines,
        'croppedCardJpegPath': croppedCardJpegPath,
      };
}
