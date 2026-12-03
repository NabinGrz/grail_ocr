import 'scan_mode.dart';

class ExtractedField<T> {
  const ExtractedField({
    this.value,
    this.source,
    this.alternates = const [],
  });

  final T? value;
  final String? source;
  final List<T> alternates;

  bool get hasValue => value != null;

  ExtractedField<T> copyWith({
    T? value,
    bool clearValue = false,
    String? source,
    List<T>? alternates,
  }) {
    return ExtractedField<T>(
      value: clearValue ? null : (value ?? this.value),
      source: source ?? this.source,
      alternates: alternates ?? this.alternates,
    );
  }

  Map<String, Object?> toJson() => {
        'value': value,
        'source': source,
        'alternates': alternates,
      };
}

class CaptureMetrics {
  const CaptureMetrics({
    required this.sharpnessScore,
    required this.glareRatio,
    this.isBlurry = false,
    this.hasGlare = false,
    this.cardAutoCropped = false,
    this.prepMs = 0,
    this.ocrMs = 0,
    this.paddleOcrMs = 0,
    this.totalMs = 0,
    this.ocrPassesUsed = 0,
    this.captureMs = 0,
    this.blurRetryCount = 0,
    this.localGlareRatio = 0.0,
    this.glareZone,
  });

  final double sharpnessScore;
  final double glareRatio;
  final bool isBlurry;
  final bool hasGlare;
  final bool cardAutoCropped;
  final int prepMs;
  final int ocrMs;
  final int paddleOcrMs;
  final int totalMs;
  final int ocrPassesUsed;
  final int captureMs;
  final int blurRetryCount;
  final double localGlareRatio;
  final String? glareZone;

  Map<String, Object?> toJson() => {
        'sharpnessScore': double.parse(sharpnessScore.toStringAsFixed(2)),
        'glareRatio': double.parse(glareRatio.toStringAsFixed(4)),
        'isBlurry': isBlurry,
        'hasGlare': hasGlare,
        'cardAutoCropped': cardAutoCropped,
        'prepMs': prepMs,
        'ocrMs': ocrMs,
        'paddleOcrMs': paddleOcrMs,
        'totalMs': totalMs,
        'ocrPassesUsed': ocrPassesUsed,
        'captureMs': captureMs,
        'blurRetryCount': blurRetryCount,
        'localGlareRatio': double.parse(localGlareRatio.toStringAsFixed(4)),
        'glareZone': glareZone,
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

  ExtractedFieldsPayload copyWith({
    ExtractedField<String>? cardName,
    ExtractedField<String>? collectorNumber,
    ExtractedField<String>? setCode,
    ExtractedField<String>? regulationMark,
    ExtractedField<int>? hp,
  }) {
    return ExtractedFieldsPayload(
      cardName: cardName ?? this.cardName,
      collectorNumber: collectorNumber ?? this.collectorNumber,
      setCode: setCode ?? this.setCode,
      regulationMark: regulationMark ?? this.regulationMark,
      hp: hp ?? this.hp,
    );
  }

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

  GradedExtractionData copyWith({
    ExtractedField<String>? grader,
    ExtractedField<String>? grade,
    ExtractedField<String>? certNumber,
    bool? certFromBarcode,
    int? releaseYear,
    String? setLine,
  }) {
    return GradedExtractionData(
      grader: grader ?? this.grader,
      grade: grade ?? this.grade,
      certNumber: certNumber ?? this.certNumber,
      certFromBarcode: certFromBarcode ?? this.certFromBarcode,
      releaseYear: releaseYear ?? this.releaseYear,
      setLine: setLine ?? this.setLine,
    );
  }

  Map<String, Object?> toJson() => {
        'grader': grader.toJson(),
        'grade': grade.toJson(),
        'certNumber': certNumber.toJson(),
        'certSource': certFromBarcode ? 'barcode' : (certNumber.source ?? 'ocr'),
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

  bool get hasRequiredFields {
    if (mode == ScanMode.graded) {
      return (graded?.grader.hasValue ?? false) &&
          (graded?.grade.hasValue ?? false) &&
          (graded?.certNumber.hasValue ?? false);
    }
    return extracted.cardName.hasValue && extracted.collectorNumber.hasValue;
  }

  ExtractedCardData copyWith({
    bool? readyForValidation,
    ExtractedFieldsPayload? extracted,
    GradedExtractionData? graded,
    String? croppedCardJpegPath,
  }) {
    return ExtractedCardData(
      mode: mode,
      readyForValidation: readyForValidation ?? this.readyForValidation,
      captureMetrics: captureMetrics,
      extracted: extracted ?? this.extracted,
      graded: graded ?? this.graded,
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
