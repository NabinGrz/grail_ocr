import 'dart:async';
import 'dart:io';
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter_bloc/flutter_bloc.dart';

import '../../data/vision/frame_preprocessor.dart';
import '../../domain/entities/scan_mode.dart';
import '../../domain/entities/scanner_failure.dart';
import '../../domain/entities/scanner_guide_geometry.dart';
import '../bloc/scanner_cubit.dart';
import '../bloc/scanner_state.dart';
import '../widgets/debug_metrics_overlay.dart';
import '../widgets/match_confirmation_sheet.dart';
import '../widgets/viewfinder_overlay.dart';

class ScannerPage extends StatefulWidget {
  const ScannerPage({super.key});

  @override
  State<ScannerPage> createState() => _ScannerPageState();
}

class _ScannerPageState extends State<ScannerPage> with WidgetsBindingObserver {
  CameraController? _controller;
  bool _isInitializingCamera = false;
  Size _previewViewportSize = const Size(390, 844);

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    unawaited(_initCamera());
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    unawaited(_disposeCamera());
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    final controller = _controller;
    if (controller == null || !controller.value.isInitialized) {
      return;
    }
    if (state == AppLifecycleState.inactive ||
        state == AppLifecycleState.paused) {
      unawaited(_disposeCamera());
    } else if (state == AppLifecycleState.resumed) {
      unawaited(_initCamera());
    }
  }

  Future<void> _initCamera() async {
    if (_isInitializingCamera) {
      return;
    }
    _isInitializingCamera = true;
    final cubit = context.read<ScannerCubit>();

    try {
      final cameras = await availableCameras();
      if (cameras.isEmpty) {
        cubit.reportFailure(
          const ScannerFailure(
            kind: ScannerFailureKind.camera,
            message: 'No camera hardware detected on this device.',
          ),
        );
        return;
      }

      final backCamera = cameras.firstWhere(
        (c) => c.lensDirection == CameraLensDirection.back,
        orElse: () => cameras.first,
      );

      final controller = CameraController(
        backCamera,
        ResolutionPreset.high,
        enableAudio: false,
        imageFormatGroup: Platform.isIOS
            ? ImageFormatGroup.bgra8888
            : ImageFormatGroup.yuv420,
      );

      await controller.initialize();
      await controller.setFlashMode(FlashMode.off);
      await controller.setFocusMode(FocusMode.auto);
      await controller.setFocusPoint(_computeGuideCenterFocusPoint());

      final minEv = await controller.getMinExposureOffset();
      final maxEv = await controller.getMaxExposureOffset();
      final targetEv = (-0.2).clamp(minEv, maxEv).toDouble();
      await controller.setExposureOffset(targetEv);

      if (!mounted) {
        await controller.dispose();
        return;
      }

      _controller = controller;
      cubit.setFlashEnabled(false);
      cubit.setCameraReady(true);

      await controller.startImageStream(_onCameraImage);
    } catch (error) {
      if (mounted) {
        cubit.reportFailure(
          ScannerFailure(
            kind: ScannerFailureKind.camera,
            message: 'Camera initialization failed: $error',
            cause: error,
          ),
        );
      }
    } finally {
      _isInitializingCamera = false;
    }
  }

  Offset _computeGuideCenterFocusPoint() {
    final mode = context.read<ScannerCubit>().state.mode;
    final guide = ScannerGuideGeometry.computeNormalizedGuideRect(
      _previewViewportSize,
      mode,
    );
    return Offset(
      guide.center.dx.clamp(0.0, 1.0),
      guide.center.dy.clamp(0.0, 1.0),
    );
  }

  Future<void> _disposeCamera() async {
    final controller = _controller;
    _controller = null;
    if (mounted) {
      context.read<ScannerCubit>().setCameraReady(false);
    }
    if (controller != null) {
      if (controller.value.isStreamingImages) {
        await controller.stopImageStream();
      }
      await controller.dispose();
    }
  }

  void _onCameraImage(CameraImage image) {
    if (!mounted) {
      return;
    }
    final controller = _controller;
    if (controller == null || !controller.value.isInitialized) {
      return;
    }

    final cubit = context.read<ScannerCubit>();
    final state = cubit.state;

    unawaited(
      cubit.processCameraFrame(
        () => _buildRawFrameInput(
          image: image,
          sensorOrientation: controller.description.sensorOrientation,
          viewportSize: _previewViewportSize,
          mode: state.mode,
        ),
      ),
    );
  }

  RawFrameInput _buildRawFrameInput({
    required CameraImage image,
    required int sensorOrientation,
    required Size viewportSize,
    required ScanMode mode,
  }) {
    final guide = ScannerGuideGeometry.computeNormalizedGuideRect(
      viewportSize,
      mode,
    );

    final format = switch (image.format.group) {
      ImageFormatGroup.bgra8888 => RawImageFormat.bgra8888,
      ImageFormatGroup.nv21 => RawImageFormat.nv21,
      ImageFormatGroup.yuv420 => RawImageFormat.yuv420,
      ImageFormatGroup.jpeg => RawImageFormat.jpeg,
      _ => throw ScannerFailure(
          kind: ScannerFailureKind.camera,
          message: 'Unsupported camera image format: ${image.format.group}',
        ),
    };

    return RawFrameInput(
      planes: image.planes
          .map((p) => Uint8List.fromList(p.bytes))
          .toList(growable: false),
      bytesPerRow: image.planes.map((p) => p.bytesPerRow).toList(growable: false),
      bytesPerPixel:
          image.planes.map((p) => p.bytesPerPixel).toList(growable: false),
      width: image.width,
      height: image.height,
      format: format,
      sensorOrientation: sensorOrientation,
      previewAspectRatio: viewportSize.width / viewportSize.height,
      normalizedGuide: NormalizedRect(
        left: guide.left,
        top: guide.top,
        width: guide.width,
        height: guide.height,
      ),
      mode: mode,
      captureDebugSnapshot: false,
    );
  }

  Future<void> _toggleFlash() async {
    final controller = _controller;
    if (controller == null || !controller.value.isInitialized) {
      return;
    }
    final cubit = context.read<ScannerCubit>();
    final nextFlash = !cubit.state.isFlashOn;
    try {
      await controller.setFlashMode(
        nextFlash ? FlashMode.torch : FlashMode.off,
      );
      cubit.setFlashEnabled(nextFlash);
    } catch (error) {
      cubit.reportFailure(
        ScannerFailure(
          kind: ScannerFailureKind.camera,
          message: 'Failed to toggle flash: $error',
          cause: error,
        ),
      );
    }
  }

  Future<void> _onModeChanged(ScanMode mode) async {
    context.read<ScannerCubit>().setMode(mode);
    final controller = _controller;
    if (controller != null && controller.value.isInitialized) {
      try {
        await controller.setFocusPoint(_computeGuideCenterFocusPoint());
      } catch (_) {
        // Focus point re-centering is best-effort on mode toggle.
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      body: BlocBuilder<ScannerCubit, ScannerState>(
        builder: (context, state) {
          final cubit = context.read<ScannerCubit>();
          final controller = _controller;

          return LayoutBuilder(
            builder: (context, constraints) {
              _previewViewportSize = constraints.biggest;
              return Stack(
                fit: StackFit.expand,
                children: [
                  if (controller != null &&
                      controller.value.isInitialized &&
                      state.isCameraReady)
                    ClipRect(
                      child: FittedBox(
                        fit: BoxFit.cover,
                        child: SizedBox(
                          width: (controller.description.sensorOrientation % 180 == 90)
                              ? (controller.value.previewSize?.height ??
                                  constraints.maxWidth)
                              : (controller.value.previewSize?.width ??
                                  constraints.maxWidth),
                          height: (controller.description.sensorOrientation % 180 == 90)
                              ? (controller.value.previewSize?.width ??
                                  constraints.maxHeight)
                              : (controller.value.previewSize?.height ??
                                  constraints.maxHeight),
                          child: CameraPreview(controller),
                        ),
                      ),
                    )
                  else
                    const Center(
                      child: CircularProgressIndicator(color: Colors.amberAccent),
                    ),
                  ViewfinderOverlay(
                    mode: state.mode,
                    isLocked: state.isLocked,
                  ),
                  SafeArea(
                    child: Column(
                      children: [
                        _TopControlBar(
                          mode: state.mode,
                          isFlashOn: state.isFlashOn,
                          showDebugOverlay: state.showDebugOverlay,
                          onSelectMode: _onModeChanged,
                          onToggleFlash: _toggleFlash,
                          onToggleDebug: cubit.toggleDebugOverlay,
                        ),
                        if (state.nonBlockingHint != null)
                          Container(
                            margin: const EdgeInsets.symmetric(
                              horizontal: 16,
                              vertical: 4,
                            ),
                            padding: const EdgeInsets.symmetric(
                              horizontal: 12,
                              vertical: 6,
                            ),
                            decoration: BoxDecoration(
                              color: Colors.amber.shade900.withValues(alpha: 0.9),
                              borderRadius: BorderRadius.circular(16),
                            ),
                            child: Text(
                              state.nonBlockingHint!,
                              style: const TextStyle(
                                color: Colors.white,
                                fontSize: 12,
                                fontWeight: FontWeight.w600,
                              ),
                            ),
                          ),
                        if (state.failure != null)
                          Padding(
                            padding: const EdgeInsets.symmetric(
                              horizontal: 12,
                              vertical: 4,
                            ),
                            child: MaterialBanner(
                              backgroundColor: Colors.red.shade900,
                              content: Text(
                                state.failure!.message,
                                style: const TextStyle(
                                  color: Colors.white,
                                  fontSize: 12,
                                ),
                              ),
                              actions: [
                                TextButton(
                                  onPressed: cubit.clearFailure,
                                  child: const Text(
                                    'Dismiss',
                                    style: TextStyle(color: Colors.white),
                                  ),
                                ),
                              ],
                            ),
                          ),
                        if (state.showDebugOverlay)
                          Padding(
                            padding: const EdgeInsets.symmetric(
                              horizontal: 12,
                              vertical: 6,
                            ),
                            child: DebugMetricsOverlay(
                              metrics: state.debugMetrics,
                              consensusReason: state.consensusReason,
                              hasDebugSnapshots: state.hasDebugSnapshots,
                              savedDebugRoisPath: state.savedDebugRoisPath,
                              onSaveDebugRois: cubit.saveDebugRois,
                            ),
                          ),
                      ],
                    ),
                  ),
                  if (state.lockedData != null)
                    Positioned(
                      left: 0,
                      right: 0,
                      bottom: 0,
                      child: MatchConfirmationSheet(
                        data: state.lockedData!,
                        selectedFinish: state.selectedFinish,
                        onSelectFinish: cubit.selectFinish,
                        onScanNext: cubit.resumeScanning,
                      ),
                    ),
                ],
              );
            },
          );
        },
      ),
    );
  }
}

class _TopControlBar extends StatelessWidget {
  const _TopControlBar({
    required this.mode,
    required this.isFlashOn,
    required this.showDebugOverlay,
    required this.onSelectMode,
    required this.onToggleFlash,
    required this.onToggleDebug,
  });

  final ScanMode mode;
  final bool isFlashOn;
  final bool showDebugOverlay;
  final ValueChanged<ScanMode> onSelectMode;
  final VoidCallback onToggleFlash;
  final VoidCallback onToggleDebug;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
      child: Row(
        children: [
          SegmentedButton<ScanMode>(
            segments: const [
              ButtonSegment<ScanMode>(
                value: ScanMode.raw,
                label: Text('Raw'),
              ),
              ButtonSegment<ScanMode>(
                value: ScanMode.graded,
                label: Text('Graded'),
              ),
            ],
            selected: {mode},
            style: SegmentedButton.styleFrom(
              backgroundColor: Colors.black54,
              foregroundColor: Colors.white,
              selectedBackgroundColor: Colors.amberAccent,
              selectedForegroundColor: Colors.black,
            ),
            onSelectionChanged: (selection) {
              if (selection.isNotEmpty) {
                onSelectMode(selection.first);
              }
            },
          ),
          const Spacer(),
          IconButton(
            tooltip: 'Toggle Flash',
            style: IconButton.styleFrom(backgroundColor: Colors.black54),
            icon: Icon(
              isFlashOn ? Icons.flash_on : Icons.flash_off,
              color: isFlashOn ? Colors.amberAccent : Colors.white,
            ),
            onPressed: onToggleFlash,
          ),
          const SizedBox(width: 8),
          IconButton(
            tooltip: 'Toggle Debug Overlay',
            style: IconButton.styleFrom(backgroundColor: Colors.black54),
            icon: Icon(
              Icons.bug_report_outlined,
              color: showDebugOverlay ? Colors.cyanAccent : Colors.white,
            ),
            onPressed: onToggleDebug,
          ),
        ],
      ),
    );
  }
}
