enum ScannerFailureKind {
  camera,
  preprocessing,
  vision,
  database,
  unknown,
}

class ScannerFailure implements Exception {
  const ScannerFailure({
    required this.kind,
    required this.message,
    this.cause,
  });

  final ScannerFailureKind kind;
  final String message;
  final Object? cause;

  @override
  String toString() => 'ScannerFailure(${kind.name}): $message';
}
