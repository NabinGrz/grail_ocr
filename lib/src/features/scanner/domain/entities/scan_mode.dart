enum ScanMode {
  raw,
  graded,
}

enum CardFinish {
  normal('Normal'),
  reverseHolo('Reverse Holo'),
  holo('Holo'),
  firstEdSpecial('1st Ed / Special');

  const CardFinish(this.label);

  final String label;
}
