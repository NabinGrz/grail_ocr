class OcrTextBlock {
  const OcrTextBlock({
    required this.text,
    required this.left,
    required this.top,
    required this.width,
    required this.height,
    this.confidence,
  });

  factory OcrTextBlock.fromMap(Map<dynamic, dynamic> map) {
    return OcrTextBlock(
      text: (map['text'] as String? ?? '').trim(),
      left: (map['left'] as num?)?.toDouble() ?? 0.0,
      top: (map['top'] as num?)?.toDouble() ?? 0.0,
      width: (map['width'] as num?)?.toDouble() ?? 0.0,
      height: (map['height'] as num?)?.toDouble() ?? 0.0,
      confidence: (map['confidence'] as num?)?.toDouble(),
    );
  }

  final String text;
  final double left;
  final double top;
  final double width;
  final double height;
  final double? confidence;

  double get right => left + width;
  double get bottom => top + height;
}

class OcrCoordinateNormalizer {
  const OcrCoordinateNormalizer._();

  /// Converts Apple Vision bottom-left normalized box into top-left origin `[0, 1]`.
  static OcrTextBlock fromAppleVisionBox({
    required String text,
    required double originX,
    required double originY,
    required double boxWidth,
    required double boxHeight,
    double? confidence,
  }) {
    final left = originX.clamp(0.0, 1.0);
    final top = (1.0 - originY - boxHeight).clamp(0.0, 1.0);
    final width = boxWidth.clamp(0.0, 1.0 - left);
    final height = boxHeight.clamp(0.0, 1.0 - top);
    return OcrTextBlock(
      text: text.trim(),
      left: left,
      top: top,
      width: width,
      height: height,
      confidence: confidence,
    );
  }

  /// Normalizes pixel-space bounding box into top-left origin `[0, 1]`.
  static OcrTextBlock fromPixelBox({
    required String text,
    required double pixelLeft,
    required double pixelTop,
    required double pixelWidth,
    required double pixelHeight,
    required int imageWidth,
    required int imageHeight,
    double? confidence,
  }) {
    if (imageWidth <= 0 || imageHeight <= 0) {
      return OcrTextBlock(
        text: text.trim(),
        left: 0.0,
        top: 0.0,
        width: 0.0,
        height: 0.0,
        confidence: confidence,
      );
    }
    final left = (pixelLeft / imageWidth).clamp(0.0, 1.0);
    final top = (pixelTop / imageHeight).clamp(0.0, 1.0);
    final width = (pixelWidth / imageWidth).clamp(0.0, 1.0 - left);
    final height = (pixelHeight / imageHeight).clamp(0.0, 1.0 - top);
    return OcrTextBlock(
      text: text.trim(),
      left: left,
      top: top,
      width: width,
      height: height,
      confidence: confidence,
    );
  }
}
