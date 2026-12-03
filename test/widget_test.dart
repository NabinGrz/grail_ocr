import 'dart:async';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_bloc/flutter_bloc.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:grail_ocr/src/features/scanner/data/vision/frame_preprocessor.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/extracted_card_data.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/ocr_text_block.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/scan_mode.dart';
import 'package:grail_ocr/src/features/scanner/domain/entities/scanner_debug_metrics.dart';
import 'package:grail_ocr/src/features/scanner/domain/services/card_scan_pipeline.dart';
import 'package:grail_ocr/src/features/scanner/domain/services/on_device_vision_engine.dart';
import 'package:grail_ocr/src/features/scanner/presentation/bloc/scanner_cubit.dart';
import 'package:grail_ocr/src/features/scanner/presentation/bloc/scanner_state.dart';
import 'package:grail_ocr/src/features/scanner/presentation/widgets/debug_metrics_overlay.dart';
import 'package:grail_ocr/src/features/scanner/presentation/widgets/match_confirmation_sheet.dart';
import 'package:grail_ocr/src/features/scanner/presentation/widgets/viewfinder_overlay.dart';

class _DelayedFakePipeline extends CardScanPipeline {
  _DelayedFakePipeline(this.completer)
      : super(
          preprocessor: const FramePreprocessor(),
          visionEngine: _NoopVisionEngine(),
        );

  final Completer<CapturePipelineOutcome> completer;

  @override
  Future<CapturePipelineOutcome> processCapturedPhoto(
    CapturedPhotoInput input,
  ) =>
      completer.future;
}

class _NoopVisionEngine implements OnDeviceVisionEngine {
  @override
  Future<List<String>> detectBarcodes(VisionImagePayload image) async =>
      const [];

  @override
  Future<void> dispose() async {}

  @override
  Future<List<OcrTextBlock>> recognizeText(VisionImagePayload image) async =>
      const [];
}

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

  testWidgets('MatchConfirmationSheet supports inline edits, warning banner, JSON preview, Retake, and Confirm', (
    tester,
  ) async {
    CardFinish selected = CardFinish.normal;
    var retakeTapped = false;
    ExtractedCardData? confirmedData;

    const data = ExtractedCardData(
      mode: ScanMode.raw,
      readyForValidation: false,
      captureMetrics: CaptureMetrics(
        sharpnessScore: 32.0,
        glareRatio: 0.34,
        isBlurry: true,
        hasGlare: true,
        prepMs: 22,
        ocrMs: 95,
        totalMs: 117,
        ocrPassesUsed: 3,
      ),
      extracted: ExtractedFieldsPayload(
        cardName: ExtractedField<String>(
          value: 'Charizard ex',
          source: 'ocr_raw',
        ),
        collectorNumber: ExtractedField<String>(
          value: '125/197',
          source: 'ocr_clahe',
        ),
        setCode: ExtractedField<String>(value: 'OBF', source: 'ocr_clahe'),
        regulationMark: ExtractedField<String>(value: 'G', source: 'ocr_clahe'),
        hp: ExtractedField<int>(value: 330, source: 'ocr_raw'),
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
            onRetake: () => retakeTapped = true,
            onConfirm: (updated) => confirmedData = updated,
          ),
        ),
      ),
    );

    expect(find.textContaining('Blur detected'), findsOneWidget);
    expect(find.textContaining('Glare detected'), findsOneWidget);

    // Inline-edit Collector # from 125/197 -> 126/197
    await tester.enterText(
      find.widgetWithText(TextFormField, '125/197'),
      '126/197',
    );
    await tester.pump();

    await tester.tap(find.text('Preview JSON'));
    await tester.pump();
    expect(find.text('Hide JSON'), findsOneWidget);
    expect(find.textContaining('"source": "manual_edit"'), findsOneWidget);
    expect(find.textContaining('"value": "126/197"'), findsOneWidget);

    await tester.tap(find.text('Reverse Holo'));
    expect(selected, CardFinish.reverseHolo);

    await tester.tap(find.text('Retake'));
    expect(retakeTapped, isTrue);

    await tester.tap(find.text('Confirm'));
    expect(confirmedData, isNotNull);
    expect(confirmedData!.extracted.collectorNumber.value, '126/197');
    expect(confirmedData!.extracted.collectorNumber.source, 'manual_edit');
    expect(confirmedData!.readyForValidation, isTrue);
  });

  testWidgets('DebugMetricsOverlay displays timing breakdown, parsed fields, and Save Debug ROIs button', (
    tester,
  ) async {
    var saveTapped = false;
    var shareTapped = false;

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: DebugMetricsOverlay(
            metrics: const ScannerDebugMetrics(
              sharpnessScore: 128.4,
              glareRatio: 0.035,
              activeBottomPass: 'clahe',
              parsedName: 'Charizard ex',
              parsedNameSource: 'ocr_raw',
              parsedNumber: '125/197',
              parsedSetCode: 'OBF',
              parsedRegulationMark: 'G',
              parsedHp: 330,
              parserRepairs: ['spaced_slash', 'inferred_reg_mark_g'],
              prepMs: 12,
              prepDecodeMs: 4,
              prepCropMs: 5,
              prepRoiMs: 3,
              ocrMs: 30,
              ocrPasses: 2,
              totalMs: 42,
              captureMs: 640,
              blurRetryCount: 2,
              focusMs: 460,
              afLockApplied: true,
              aeLockApplied: false,
            ),
            hasDebugSnapshots: true,
            savedDebugRoisPath: '/tmp/grail_debug_rois_1',
            onSaveDebugRois: () => saveTapped = true,
            onShareDebugRois: () => shareTapped = true,
          ),
        ),
      ),
    );

    expect(find.textContaining('Glare: 3.5%'), findsOneWidget);
    expect(
      find.textContaining(
        'Timing: prep 12ms (dec:4/crop:5/roi:3) | ocr 30ms (2p) | total 42ms | autoCrop=NO | pass: clahe',
      ),
      findsOneWidget,
    );
    expect(
      find.textContaining('Capture: 640ms | retries=2'),
      findsOneWidget,
    );
    expect(
      find.textContaining('AF/AE: focus 460ms | afLock=ON | aeLock=OFF'),
      findsOneWidget,
    );
    expect(
      find.textContaining(
        'Parsed: name=Charizard ex | src=ocr_raw | #=125/197 | set=OBF | reg=G | HP=330 | repairs=spaced_slash;inferred_reg_mark_g',
      ),
      findsOneWidget,
    );
    expect(find.text('Save Debug ROIs'), findsOneWidget);
    expect(find.text('Share'), findsOneWidget);
    expect(find.textContaining('/tmp/grail_debug_rois_1'), findsOneWidget);

    await tester.tap(find.text('Save Debug ROIs'));
    expect(saveTapped, isTrue);

    await tester.tap(find.text('Share'));
    expect(shareTapped, isTrue);
  });

  testWidgets('Capture button transitions through Extracting state to MatchConfirmationSheet', (
    tester,
  ) async {
    final completer = Completer<CapturePipelineOutcome>();
    final tempDir = Directory.systemTemp.createTempSync('grail_widget_cap_');
    addTearDown(() {
      if (tempDir.existsSync()) {
        tempDir.deleteSync(recursive: true);
      }
    });
    final photoFile = File('${tempDir.path}/raw.jpg')
      ..writeAsBytesSync([1, 2, 3]);

    final cubit = ScannerCubit(
      pipeline: _DelayedFakePipeline(completer),
      hapticFeedback: () async {},
      tempDirectoryProvider: () async => tempDir,
    );
    addTearDown(cubit.close);
    cubit.setCameraReady(true);

    Future<void>? pendingCapture;

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: BlocProvider<ScannerCubit>.value(
            value: cubit,
            child: BlocBuilder<ScannerCubit, ScannerState>(
              builder: (context, state) {
                if (state.capturedData != null) {
                  return MatchConfirmationSheet(
                    data: state.capturedData!,
                    selectedFinish: state.selectedFinish,
                    onSelectFinish: cubit.selectFinish,
                    onRetake: cubit.retakeCapture,
                    onConfirm: cubit.confirmCapture,
                  );
                }
                return Center(
                  child: FilledButton(
                    onPressed: state.isCameraReady && !state.isCapturing
                        ? () {
                            pendingCapture = cubit.captureAndExtract(
                              photoPath: photoFile.path,
                              viewportSize: const Size(390, 844),
                            );
                          }
                        : null,
                    child: Text(state.isCapturing ? 'Extracting...' : 'Capture'),
                  ),
                );
              },
            ),
          ),
        ),
      ),
    );

    expect(find.text('Capture'), findsOneWidget);
    await tester.tap(find.text('Capture'));
    await tester.pump();
    expect(find.text('Extracting...'), findsOneWidget);

    completer.complete(
      CapturePipelineOutcome(
        extractedData: const ExtractedCardData(
          mode: ScanMode.raw,
          readyForValidation: true,
          captureMetrics: CaptureMetrics(
            sharpnessScore: 95.0,
            glareRatio: 0.04,
            prepMs: 20,
            ocrMs: 60,
            totalMs: 80,
            ocrPassesUsed: 2,
          ),
          extracted: ExtractedFieldsPayload(
            cardName: ExtractedField<String>(
              value: 'Gholdengo ex',
              source: 'ocr_raw',
            ),
            collectorNumber: ExtractedField<String>(
              value: '139/182',
              source: 'ocr_raw',
            ),
          ),
        ),
        debugMetrics: const ScannerDebugMetrics(),
        debugSource: CaptureDebugSource(
          mode: ScanMode.raw,
          croppedCard: CroppedCardSnapshot(
            bgrBytes: Uint8List.fromList([0, 0, 0]),
            width: 1,
            height: 1,
          ),
        ),
      ),
    );
    await pendingCapture;
    await tester.pumpAndSettle();

    expect(find.byType(MatchConfirmationSheet), findsOneWidget);
    expect(find.widgetWithText(TextFormField, 'Gholdengo ex'), findsOneWidget);
    expect(find.widgetWithText(TextFormField, '139/182'), findsOneWidget);
  });

  testWidgets('MatchConfirmationSheet displays best-of-N blur guidance when blurRetryCount > 0', (
    tester,
  ) async {
    const data = ExtractedCardData(
      mode: ScanMode.raw,
      readyForValidation: false,
      captureMetrics: CaptureMetrics(
        sharpnessScore: 28.0,
        glareRatio: 0.02,
        isBlurry: true,
        prepMs: 20,
        ocrMs: 80,
        totalMs: 100,
        ocrPassesUsed: 2,
        captureMs: 680,
        blurRetryCount: 2,
      ),
      extracted: ExtractedFieldsPayload(
        cardName: ExtractedField<String>(value: 'Pikachu', source: 'ocr_raw'),
        collectorNumber: ExtractedField<String>(
          value: '025/198',
          source: 'ocr_raw',
        ),
      ),
    );

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: MatchConfirmationSheet(
            data: data,
            selectedFinish: CardFinish.normal,
            onSelectFinish: (_) {},
            onRetake: () {},
            onConfirm: (_) {},
          ),
        ),
      ),
    );

    expect(find.textContaining('Blur detected'), findsOneWidget);
    expect(
      find.textContaining(
        'Blur detected (best of 3) - hold steady or tap card to focus',
      ),
      findsOneWidget,
    );
  });

  testWidgets('DebugMetricsOverlay renders LocalGlare line with (would flag) marker above threshold', (
    tester,
  ) async {
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: DebugMetricsOverlay(
            metrics: const ScannerDebugMetrics(
              sharpnessScore: 115.0,
              glareRatio: 0.12,
              localGlareRatio: 0.221,
              glareZone: 'bottomLeft',
              prepMs: 18,
              ocrMs: 40,
              ocrPasses: 2,
              totalMs: 58,
            ),
            onSaveDebugRois: () {},
          ),
        ),
      ),
    );

    expect(
      find.text('LocalGlare: max 22.1% @bottomLeft (would flag)'),
      findsOneWidget,
    );

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: DebugMetricsOverlay(
            metrics: const ScannerDebugMetrics(
              sharpnessScore: 115.0,
              glareRatio: 0.05,
              localGlareRatio: 0.120,
              glareZone: 'topStrip',
              prepMs: 18,
              ocrMs: 40,
              ocrPasses: 2,
              totalMs: 58,
            ),
            onSaveDebugRois: () {},
          ),
        ),
      ),
    );

    expect(
      find.text('LocalGlare: max 12.0% @topStrip'),
      findsOneWidget,
    );
  });

  testWidgets('MatchConfirmationSheet shows actionable glare guidance preserving Glare detected substring', (
    tester,
  ) async {
    const data = ExtractedCardData(
      mode: ScanMode.raw,
      readyForValidation: false,
      captureMetrics: CaptureMetrics(
        sharpnessScore: 100.0,
        glareRatio: 0.35,
        hasGlare: true,
        prepMs: 20,
        ocrMs: 80,
        totalMs: 100,
        ocrPassesUsed: 2,
      ),
      extracted: ExtractedFieldsPayload(
        cardName: ExtractedField<String>(value: 'Pikachu', source: 'ocr_raw'),
        collectorNumber: ExtractedField<String>(
          value: '025/198',
          source: 'ocr_raw',
        ),
      ),
    );

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: MatchConfirmationSheet(
            data: data,
            selectedFinish: CardFinish.normal,
            onSelectFinish: (_) {},
            onRetake: () {},
            onConfirm: (_) {},
          ),
        ),
      ),
    );

    expect(find.textContaining('Glare detected'), findsOneWidget);
    expect(
      find.textContaining(
        'Glare detected - tilt the card slightly to avoid reflections',
      ),
      findsOneWidget,
    );
  });

  testWidgets('DebugMetricsOverlay renders 2A/2A.1 Crop, Sharpness, Contours, Luma, and Passes lines', (
    tester,
  ) async {
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: DebugMetricsOverlay(
            metrics: const ScannerDebugMetrics(
              sharpnessScore: 259.6,
              topStripSharpness: 182.4,
              bottomStripSharpness: 94.2,
              glareRatio: 0.0,
              cardAutoCropped: false,
              autoCropStrategy: 'fallback',
              autoCropFallbackReason: 'area_too_small',
              autoCropAreaFraction: 0.24,
              topCandidateContours: [
                '#1:a=0.24/ar=0.71/v=6/area_too_small',
                '#2:a=0.09/ar=1.10/v=8/area_too_small',
              ],
              blMeanLuma: 104.2,
              blIsDark: true,
              brMeanLuma: 158.7,
              brIsDark: false,
              roiMeanLuma: 132.0,
              roiIsDark: false,
              ocrPassSequence: [
                'topStrip',
                'bottomLeft(inverted)',
                'bottomRight(inverted)',
              ],
              collectorNumberPass: 'bottomRight(inverted)',
            ),
            onSaveDebugRois: () {},
          ),
        ),
      ),
    );

    expect(
      find.text('[OK] Sharp: 259.6 (Top:182.4 Bot:94.2) | Glare: 0.0%'),
      findsOneWidget,
    );
    expect(
      find.text('Crop: FALLBACK(area_too_small) | area=0.24'),
      findsOneWidget,
    );
    expect(
      find.text(
        'Top3Contours: #1:a=0.24/ar=0.71/v=6/area_too_small | #2:a=0.09/ar=1.10/v=8/area_too_small',
      ),
      findsOneWidget,
    );
    expect(
      find.text('Luma(thr=115/90): BL=104(DARK) BR=159(LIGHT) Strip=132(LIGHT)'),
      findsOneWidget,
    );
    expect(
      find.text(
        'Passes(3): topStrip; bottomLeft(inverted); bottomRight(inverted) | #=bottomRight(inverted)',
      ),
      findsOneWidget,
    );
  });

  testWidgets('MatchConfirmationSheet renders inferred badges for rule_inferred name and inferred_reg_mark_g while remaining editable', (
    tester,
  ) async {
    const data = ExtractedCardData(
      mode: ScanMode.raw,
      readyForValidation: true,
      captureMetrics: CaptureMetrics(
        sharpnessScore: 300.0,
        glareRatio: 0.0,
        isBlurry: false,
        hasGlare: false,
        cardAutoCropped: true,
      ),
      extracted: ExtractedFieldsPayload(
        cardName: ExtractedField(value: 'Bellibolt ex', source: 'rule_inferred'),
        collectorNumber: ExtractedField(value: '237/193', source: 'ocr_inverted'),
        setCode: ExtractedField(value: 'PAL', source: 'ocr_inverted'),
        regulationMark: ExtractedField(value: 'G', source: 'inferred_reg_mark_g'),
        hp: ExtractedField(value: 280, source: 'ocr_raw'),
      ),
    );

    ExtractedCardData? confirmed;
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: MatchConfirmationSheet(
            data: data,
            selectedFinish: CardFinish.normal,
            onSelectFinish: (_) {},
            onRetake: () {},
            onConfirm: (d) => confirmed = d,
          ),
        ),
      ),
    );

    expect(find.text('inferred'), findsNWidgets(2));

    await tester.enterText(
      find.widgetWithText(TextFormField, 'Bellibolt ex'),
      'Bellibolt',
    );
    await tester.pump();
    expect(find.text('inferred'), findsOneWidget);
    expect(find.text('Card Name (edited)'), findsOneWidget);

    await tester.tap(find.text('Confirm'));
    await tester.pump();
    expect(confirmed?.extracted.cardName.source, 'manual_edit');
    expect(confirmed?.extracted.regulationMark.source, 'inferred_reg_mark_g');
  });
}
