import 'dart:async';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter_bloc/flutter_bloc.dart';

import '../../domain/entities/scan_mode.dart';
import '../../domain/entities/scanner_failure.dart';
import '../../domain/entities/scanner_guide_geometry.dart';
import '../bloc/scanner_cubit.dart';
import '../bloc/scanner_state.dart';
import '../camera/camera_capture_session.dart';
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
  bool _isDisposingCamera = false;
  bool _isPausedOrInactive = false;
  Size _previewViewportSize = const Size(390, 844);
  Size? _appliedViewportFocusSize;
  bool _isApplyingViewportFocus = false;
  DateTime? _lastTapFocusAt;
  Offset? _focusRingOffset;
  Timer? _focusRingTimer;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    unawaited(_initCamera());
  }

  @override
  void dispose() {
    _focusRingTimer?.cancel();
    WidgetsBinding.instance.removeObserver(this);
    unawaited(_disposeCamera());
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.resumed) {
      _isPausedOrInactive = false;
      final controller = _controller;
      if (!_isInitializingCamera &&
          !_isDisposingCamera &&
          (controller == null || !controller.value.isInitialized)) {
        unawaited(_initCamera());
      }
      return;
    }

    if (state == AppLifecycleState.inactive ||
        state == AppLifecycleState.paused) {
      _isPausedOrInactive = true;
      final controller = _controller;
      if (controller != null && controller.value.isInitialized) {
        unawaited(_disposeCamera());
      }
    }
  }

  Future<void> _initCamera() async {
    if (_isInitializingCamera || _isDisposingCamera || _isPausedOrInactive) {
      return;
    }
    _isInitializingCamera = true;
    final cubit = context.read<ScannerCubit>();

    try {
      final cameras = await availableCameras();
      if (!mounted || _isPausedOrInactive) {
        return;
      }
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
        ResolutionPreset.veryHigh,
        enableAudio: false,
      );

      await controller.initialize();
      await controller.setFlashMode(FlashMode.off);
      await controller.setFocusMode(FocusMode.auto);
      try {
        await controller.setExposureMode(ExposureMode.auto);
      } catch (_) {
        // Some camera HALs throw on explicit ExposureMode.auto; continue cleanly.
      }
      final initialPoint = _computeGuideCenterFocusPoint();
      try {
        await controller.setFocusPoint(initialPoint);
        await controller.setExposurePoint(initialPoint);
      } catch (_) {
        // Point metering may be unsupported on some devices.
      }
      _appliedViewportFocusSize = null;

      final minEv = await controller.getMinExposureOffset();
      final maxEv = await controller.getMaxExposureOffset();
      final targetEv = (-0.2).clamp(minEv, maxEv).toDouble();
      await controller.setExposureOffset(targetEv);

      if (!mounted || _isPausedOrInactive) {
        await controller.dispose();
        return;
      }

      _controller = controller;
      cubit.setFlashEnabled(false);
      cubit.setCameraReady(true);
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

  bool _hasRecentTapFocus() {
    final lastTap = _lastTapFocusAt;
    if (lastTap == null) {
      return false;
    }
    return DateTime.now().difference(lastTap).inMilliseconds <=
        kTapFocusValidityMs;
  }

  Future<void> _applyGuideCenterFocusAndExposure() async {
    final controller = _controller;
    if (!mounted ||
        controller == null ||
        !controller.value.isInitialized ||
        _isApplyingViewportFocus ||
        _hasRecentTapFocus()) {
      return;
    }
    _isApplyingViewportFocus = true;
    final targetSize = _previewViewportSize;
    final point = _computeGuideCenterFocusPoint();
    try {
      await controller.setFocusPoint(point);
      await controller.setExposurePoint(point);
      _appliedViewportFocusSize = targetSize;
    } catch (_) {
      // Mark applied to avoid re-running every frame if HAL rejects point metering.
      _appliedViewportFocusSize = targetSize;
    } finally {
      _isApplyingViewportFocus = false;
    }
  }

  Future<void> _disposeCamera() async {
    if (_isDisposingCamera) {
      return;
    }
    _isDisposingCamera = true;
    try {
      final controller = _controller;
      _controller = null;
      _appliedViewportFocusSize = null;
      _lastTapFocusAt = null;
      if (mounted) {
        final cubit = context.read<ScannerCubit>();
        cubit.cancelCapture();
        cubit.setCameraReady(false);
      }
      if (controller != null) {
        await controller.dispose();
      }
    } finally {
      _isDisposingCamera = false;
    }
  }

  Future<void> _onTapToFocus(TapUpDetails details) async {
    final controller = _controller;
    if (controller == null || !controller.value.isInitialized) {
      return;
    }
    final cubit = context.read<ScannerCubit>();
    if (cubit.state.isLocked || cubit.state.isCapturing) {
      return;
    }

    final guide = ScannerGuideGeometry.computeGuideRect(
      _previewViewportSize,
      cubit.state.mode,
    );
    if (!guide.contains(details.localPosition)) {
      return;
    }

    final normalized = Offset(
      (details.localPosition.dx / _previewViewportSize.width).clamp(0.0, 1.0),
      (details.localPosition.dy / _previewViewportSize.height).clamp(0.0, 1.0),
    );
    _lastTapFocusAt = DateTime.now();

    setState(() {
      _focusRingOffset = details.localPosition;
    });
    _focusRingTimer?.cancel();
    _focusRingTimer = Timer(const Duration(milliseconds: 700), () {
      if (mounted) {
        setState(() {
          _focusRingOffset = null;
        });
      }
    });

    try {
      await controller.setFocusPoint(normalized);
      await controller.setExposurePoint(normalized);
    } catch (_) {
      // Some camera HALs throw on unsupported point metering; ignore cleanly.
    }
  }

  Future<void> _onCapturePressed() async {
    final controller = _controller;
    final cubit = context.read<ScannerCubit>();
    if (controller == null ||
        !controller.value.isInitialized ||
        !cubit.state.isCameraReady ||
        cubit.state.isCapturing) {
      return;
    }

    if (!cubit.beginCapture(
      status: kEnableAfAeLockOnCapture ? 'Focusing...' : 'Capturing...',
    )) {
      return;
    }

    final captureWatch = Stopwatch()..start();
    BestFrameSelection? selection;
    try {
      selection =
          await CameraCaptureSession.runWithFocusAndExposureLock<BestFrameSelection?>(
        target: CameraControllerFocusLockTarget(controller),
        guideCenterPoint: _computeGuideCenterFocusPoint(),
        lastTapFocusAt: _lastTapFocusAt,
        onStatusChanged: (status) {
          if (mounted) {
            cubit.updateCaptureStatus(status);
          }
        },
        action: (lockResult) async {
          return cubit.acquireBestFrame(
            capturePhoto: () async {
              if (!mounted ||
                  _controller != controller ||
                  !controller.value.isInitialized) {
                return null;
              }
              final photo = await controller.takePicture();
              return photo.path;
            },
            viewportSize: _previewViewportSize,
            sensorOrientation: controller.description.sensorOrientation,
            captureWatch: captureWatch,
            focusMs: lockResult.focusDurationMs,
            afLockApplied: lockResult.afLockApplied,
            aeLockApplied: lockResult.aeLockApplied,
          );
        },
      );

      if (selection == null ||
          !mounted ||
          !cubit.state.isCameraReady ||
          !cubit.state.isCapturing) {
        cubit.cancelCapture();
        return;
      }

      final readySelection = selection;
      selection = null;
      // AF/AE auto modes have already been restored by runWithFocusAndExposureLock
      // before OCR begins.
      await cubit.extractBestFrame(readySelection);
    } catch (error) {
      cubit.cancelCapture();
      if (mounted) {
        cubit.reportFailure(
          ScannerFailure(
            kind: ScannerFailureKind.camera,
            message: 'Failed to capture photo: $error',
            cause: error,
          ),
        );
      }
    } finally {
      if (selection != null) {
        cubit.discardBestFrame(selection);
        selection = null;
      }
    }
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
    _lastTapFocusAt = null;
    final controller = _controller;
    if (controller != null && controller.value.isInitialized) {
      final point = _computeGuideCenterFocusPoint();
      _appliedViewportFocusSize = _previewViewportSize;
      try {
        await controller.setFocusPoint(point);
        await controller.setExposurePoint(point);
      } catch (_) {
        // Focus/exposure point re-centering is best-effort on mode toggle.
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      body: BlocListener<ScannerCubit, ScannerState>(
        listenWhen: (previous, current) =>
            current.savedDebugRoisPath != null &&
            current.savedDebugRoisPath != previous.savedDebugRoisPath,
        listener: (context, state) {
          final savedPath = state.savedDebugRoisPath;
          if (savedPath == null) {
            return;
          }
          final cubit = context.read<ScannerCubit>();
          ScaffoldMessenger.of(context)
            ..hideCurrentSnackBar()
            ..showSnackBar(
              SnackBar(
                behavior: SnackBarBehavior.floating,
                duration: const Duration(seconds: 6),
                content: Text(
                  'Saved Debug ROIs:\n$savedPath',
                  style: const TextStyle(fontSize: 12),
                ),
                action: SnackBarAction(
                  label: 'Share',
                  onPressed: cubit.shareDebugRois,
                ),
              ),
            );
        },
        child: BlocBuilder<ScannerCubit, ScannerState>(
        builder: (context, state) {
          final cubit = context.read<ScannerCubit>();
          final controller = _controller;

          return LayoutBuilder(
            builder: (context, constraints) {
              _previewViewportSize = constraints.biggest;
              if (controller != null &&
                  controller.value.isInitialized &&
                  state.isCameraReady &&
                  _appliedViewportFocusSize != _previewViewportSize &&
                  !_isApplyingViewportFocus &&
                  !_hasRecentTapFocus()) {
                WidgetsBinding.instance.addPostFrameCallback((_) {
                  unawaited(_applyGuideCenterFocusAndExposure());
                });
              }
              return Stack(
                fit: StackFit.expand,
                children: [
                  if (controller != null &&
                      controller.value.isInitialized &&
                      state.isCameraReady)
                    GestureDetector(
                      behavior: HitTestBehavior.translucent,
                      onTapUp: _onTapToFocus,
                      child: ClipRect(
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
                      ),
                    )
                  else
                    const Center(
                      child: CircularProgressIndicator(color: Colors.amberAccent),
                    ),
                  IgnorePointer(
                    child: ViewfinderOverlay(
                      mode: state.mode,
                      isLocked: state.isLocked,
                    ),
                  ),
                  if (_focusRingOffset != null)
                    Positioned(
                      left: _focusRingOffset!.dx - 24,
                      top: _focusRingOffset!.dy - 24,
                      child: IgnorePointer(
                        child: Container(
                          width: 48,
                          height: 48,
                          decoration: BoxDecoration(
                            shape: BoxShape.circle,
                            border: Border.all(
                              color: Colors.amberAccent,
                              width: 2,
                            ),
                          ),
                        ),
                      ),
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
                              hasDebugSnapshots: state.hasDebugSnapshots,
                              savedDebugRoisPath: state.savedDebugRoisPath,
                              forcePaddleForBottom: state.forcePaddleForBottom,
                              onSaveDebugRois: cubit.saveDebugRois,
                              onShareDebugRois: cubit.shareDebugRois,
                              onToggleForcePaddle:
                                  cubit.toggleForcePaddleForBottom,
                            ),
                          ),
                      ],
                    ),
                  ),
                  if (!state.isLocked)
                    Positioned(
                      left: 0,
                      right: 0,
                      bottom: 24,
                      child: SafeArea(
                        top: false,
                        child: Center(
                          child: _CaptureShutterButton(
                            isEnabled: state.isCameraReady && !state.isCapturing,
                            isCapturing: state.isCapturing,
                            captureStatus: state.captureStatus,
                            onPressed: _onCapturePressed,
                          ),
                        ),
                      ),
                    ),
                  if (state.capturedData != null)
                    Positioned(
                      left: 0,
                      right: 0,
                      bottom: 0,
                      child: MatchConfirmationSheet(
                        data: state.capturedData!,
                        selectedFinish: state.selectedFinish,
                        onSelectFinish: cubit.selectFinish,
                        onRetake: cubit.retakeCapture,
                        onConfirm: cubit.confirmCapture,
                      ),
                    ),
                ],
              );
            },
          );
        },
      ),
      ),
    );
  }
}

class _CaptureShutterButton extends StatelessWidget {
  const _CaptureShutterButton({
    required this.isEnabled,
    required this.isCapturing,
    required this.onPressed,
    this.captureStatus,
  });

  final bool isEnabled;
  final bool isCapturing;
  final VoidCallback onPressed;
  final String? captureStatus;

  @override
  Widget build(BuildContext context) {
    return FilledButton.icon(
      onPressed: isEnabled ? onPressed : null,
      style: FilledButton.styleFrom(
        backgroundColor: Colors.amberAccent,
        foregroundColor: Colors.black,
        disabledBackgroundColor: Colors.white24,
        disabledForegroundColor: Colors.white70,
        padding: const EdgeInsets.symmetric(horizontal: 28, vertical: 14),
        shape: const StadiumBorder(),
      ),
      icon: isCapturing
          ? const SizedBox(
              width: 18,
              height: 18,
              child: CircularProgressIndicator(
                strokeWidth: 2.2,
                color: Colors.white,
              ),
            )
          : const Icon(Icons.camera_alt_rounded, size: 22),
      label: Text(
        isCapturing ? (captureStatus ?? 'Extracting...') : 'Capture',
        style: const TextStyle(
          fontSize: 15,
          fontWeight: FontWeight.w700,
        ),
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
          const SizedBox(width: 6),
          IconButton(
            tooltip: 'Toggle Debug Overlay',
            style: IconButton.styleFrom(
              backgroundColor:
                  showDebugOverlay ? Colors.cyanAccent : Colors.black54,
            ),
            icon: Icon(
              Icons.bug_report,
              color: showDebugOverlay ? Colors.black : Colors.white,
            ),
            onPressed: onToggleDebug,
          ),
        ],
      ),
    );
  }
}
