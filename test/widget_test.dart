import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:grail_ocr/src/features/scanner/domain/entities/extracted_card_data.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/scan_mode.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/scanner_debug_metrics.dart';
import 'package:grail_ocr/src/features/scanner/presentation/widgets/debug_metrics_overlay.dart';
import 'package:grail_ocr/src/features/scanner/presentation/widgets/match_confirmation_sheet.dart';
import 'package:grail_ocr/src/features/scanner/presentation/widgets/viewfinder_overlay.dart';

void main() {
  testWidgets('ViewfinderOverlay renders in raw and graded modes', (tester) async {
    await tester.pumpWidget(
      const MaterialApp(
        home: Scaffold(
          body: ViewfinderOverlay(mode: ScanMode.raw, isLocked: false),
        ),
      ),
    );
    expect(find.byType(ViewfinderOverlay), findsOneWidget);

    await tester.pumpWidget(
      const MaterialApp(
        home: Scaffold(
          body: ViewfinderOverlay(mode: ScanMode.graded, isLocked: true),
        ),
      ),
    );
    expect(find.byType(ViewfinderOverlay), findsOneWidget);
  });

  testWidgets('MatchConfirmationSheet renders ExtractedCardData, votes, and JSON toggle', (
    tester,
  ) async {
    CardFinish selected = CardFinish.normal;
    var scanNextTapped = false;

    const data = ExtractedCardData(
      mode: ScanMode.graded,
      readyForValidation: true,
      captureMetrics: CaptureMetrics(
        framesEvaluated: 4,
        sharpnessScore: 145.2,
        glareRatio: 0.021,
      ),
      extracted: ExtractedFieldsPayload(
        cardName: ExtractedField<String>(value: 'Charizard ex', votes: 4),
        collectorNumber: ExtractedField<String>(value: '125/197', votes: 4),
        setCode: ExtractedField<String>(value: 'OBF', votes: 3),
        regulationMark: ExtractedField<String>(value: 'G', votes: 3),
        hp: ExtractedField<int>(value: 330, votes: 4),
      ),
      graded: GradedExtractionData(
        grader: ExtractedField<String>(value: 'PSA', votes: 4),
        grade: ExtractedField<String>(value: 'GEM MT 10', votes: 4),
        certNumber: ExtractedField<String>(value: '84210945', votes: 4),
        certFromBarcode: true,
      ),
      croppedCardJpegPath: '/tmp/grail_card_1.jpg',
    );

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: MatchConfirmationSheet(
            data: data,
            selectedFinish: selected,
            onSelectFinish: (finish) => selected = finish,
            onScanNext: () => scanNextTapped = true,
          ),
        ),
      ),
    );

    expect(find.text('Charizard ex'), findsOneWidget);
    expect(find.textContaining('PSA'), findsOneWidget);
    expect(find.textContaining('84210945'), findsOneWidget);
    expect(find.text('Preview JSON'), findsOneWidget);

    await tester.tap(find.text('Preview JSON'));
    await tester.pump();
    expect(find.text('Hide JSON'), findsOneWidget);
    expect(find.textContaining('"readyForValidation": true'), findsOneWidget);

    await tester.tap(find.text('Reverse Holo'));
    expect(selected, CardFinish.reverseHolo);

    await tester.tap(find.text('Scan Next Card'));
    expect(scanNextTapped, isTrue);
  });

  testWidgets('DebugMetricsOverlay shows glare, bottom pass, and Save Debug ROIs button', (
    tester,
  ) async {
    var saveTapped = false;

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: DebugMetricsOverlay(
            metrics: const ScannerDebugMetrics(
              sharpnessScore: 128.4,
              glareRatio: 0.035,
              activeBottomPass: 'clahe',
              parsedName: 'Charizard ex',
              parsedNumber: '125/197',
              prepMs: 12,
              ocrMs: 30,
              ocrPasses: 2,
              fieldVotes: [
                FieldVoteProgress(
                  label: 'Name',
                  bestValue: 'Charizard ex',
                  votes: 2,
                  windowSize: 2,
                ),
              ],
              latencyMs: 42,
            ),
            consensusReason: 'Votes: name=2/2, #=2/2',
            hasDebugSnapshots: true,
            savedDebugRoisPath: '/tmp/grail_debug_rois_1',
            onSaveDebugRois: () => saveTapped = true,
          ),
        ),
      ),
    );

    expect(find.textContaining('Glare: 3.5%'), findsOneWidget);
    expect(find.textContaining('Timing: prep 12ms | ocr 30ms (2p) | total 42ms'), findsOneWidget);
    expect(find.textContaining('Parsed: name=Charizard ex | #=125/197'), findsOneWidget);
    expect(find.textContaining('Bottom pass: clahe'), findsOneWidget);
    expect(find.text('Save Debug ROIs'), findsOneWidget);
    expect(find.textContaining('/tmp/grail_debug_rois_1'), findsOneWidget);

    await tester.tap(find.text('Save Debug ROIs'));
    expect(saveTapped, isTrue);
  });
}
