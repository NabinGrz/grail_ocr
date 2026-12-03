import 'dart:async';
import 'dart:math' as math;
import 'dart:ui';

import 'package:camera/camera.dart';

/// Kill-switch to disable pre-capture AF/AE locking if a device HAL
/// misbehaves (e.g. stalls on `FocusMode.locked` or `ExposureMode.locked`).
const bool kEnableAfAeLockOnCapture = false;

/// Window during which a user's tap-to-focus point stays authoritative before
/// capture re-centers AF/AE onto the viewfinder guide center.
const int kTapFocusValidityMs = 5000;

/// Convergence delay after setting AF/AE metering points before locking.
const int kAfSettleMs = 450;

/// Upper bound (ms) for the entire pre-capture AF/AE point + settle + lock
/// phase so capture never stalls on slow or buggy HALs.
const int kAfAeLockTimeoutMs = 900;

abstract class CameraFocusLockTarget {
  Future<void> setFocusPoint(Offset point);

  Future<void> setExposurePoint(Offset point);

  Future<void> setFocusMode(FocusMode mode);

  Future<void> setExposureMode(ExposureMode mode);
}

class CameraControllerFocusLockTarget implements CameraFocusLockTarget {
  const CameraControllerFocusLockTarget(this._controller);

  final CameraController _controller;

  @override
  Future<void> setFocusPoint(Offset point) => _controller.setFocusPoint(point);

  @override
  Future<void> setExposurePoint(Offset point) =>
      _controller.setExposurePoint(point);

  @override
  Future<void> setFocusMode(FocusMode mode) => _controller.setFocusMode(mode);

  @override
  Future<void> setExposureMode(ExposureMode mode) =>
      _controller.setExposureMode(mode);
}

class CaptureFocusLockResult {
  const CaptureFocusLockResult({
    required this.afLockApplied,
    required this.aeLockApplied,
    required this.focusDurationMs,
  });

  final bool afLockApplied;
  final bool aeLockApplied;
  final int focusDurationMs;
}

/// Coordinates pre-capture AF/AE convergence and locking across one or more
/// `takePicture` calls, guaranteeing restoration to `auto` in `finally`.
class CameraCaptureSession {
  const CameraCaptureSession._();

  static Future<T> runWithFocusAndExposureLock<T>({
    required CameraFocusLockTarget target,
    required Offset guideCenterPoint,
    required Future<T> Function(CaptureFocusLockResult lockResult) action,
    DateTime? lastTapFocusAt,
    void Function(String status)? onStatusChanged,
    bool enableLock = kEnableAfAeLockOnCapture,
    DateTime Function()? clock,
    Future<void> Function(Duration duration)? delay,
  }) async {
    final now = clock ?? DateTime.now;
    final wait = delay ?? Future<void>.delayed;

    if (!enableLock) {
      onStatusChanged?.call('Capturing...');
      return action(
        const CaptureFocusLockResult(
          afLockApplied: false,
          aeLockApplied: false,
          focusDurationMs: 0,
        ),
      );
    }

    // Device/HAL variance: Android Camera2/CameraX HALs vary widely in AF/AE
    // support. Some devices throw on setFocusPoint/setExposurePoint or reject
    // FocusMode.locked / ExposureMode.locked, and CameraX startFocusAndMetering
    // can stall on low-contrast or reflective foil surfaces. Every step below
    // is best-effort inside try/catch, bounded overall by kAfAeLockTimeoutMs,
    // and guaranteed to restore FocusMode.auto + ExposureMode.auto in finally.
    onStatusChanged?.call('Focusing...');
    final focusWatch = Stopwatch()..start();

    Duration remainingBudget() {
      final remainingMs = kAfAeLockTimeoutMs - focusWatch.elapsedMilliseconds;
      return Duration(milliseconds: math.max(0, remainingMs));
    }

    var afLockApplied = false;
    var aeLockApplied = false;

    try {
      final hasRecentTapFocus = lastTapFocusAt != null &&
          now().difference(lastTapFocusAt).inMilliseconds <=
              kTapFocusValidityMs;

      if (!hasRecentTapFocus) {
        final afPointBudget = remainingBudget();
        if (afPointBudget > Duration.zero) {
          try {
            await target.setFocusPoint(guideCenterPoint).timeout(afPointBudget);
          } catch (_) {
            // Best-effort: some HALs reject AF point metering.
          }
        }
        final aePointBudget = remainingBudget();
        if (aePointBudget > Duration.zero) {
          try {
            await target
                .setExposurePoint(guideCenterPoint)
                .timeout(aePointBudget);
          } catch (_) {
            // Best-effort: some HALs reject AE point metering.
          }
        }
      }

      final settleMs = math.min(kAfSettleMs, remainingBudget().inMilliseconds);
      if (settleMs > 0) {
        await wait(Duration(milliseconds: settleMs));
      }

      final afLockBudget = remainingBudget();
      if (afLockBudget > Duration.zero) {
        try {
          await target.setFocusMode(FocusMode.locked).timeout(afLockBudget);
          afLockApplied = true;
        } catch (_) {
          // Continue capture if AF lock is unsupported or times out.
        }
      }

      final aeLockBudget = remainingBudget();
      if (aeLockBudget > Duration.zero) {
        try {
          await target.setExposureMode(ExposureMode.locked).timeout(aeLockBudget);
          aeLockApplied = true;
        } catch (_) {
          // Continue capture if AE lock is unsupported or times out.
        }
      }

      focusWatch.stop();
      final lockResult = CaptureFocusLockResult(
        afLockApplied: afLockApplied,
        aeLockApplied: aeLockApplied,
        focusDurationMs: focusWatch.elapsedMilliseconds,
      );

      onStatusChanged?.call('Capturing...');
      return await action(lockResult);
    } finally {
      try {
        await target.setFocusMode(FocusMode.auto);
      } catch (_) {
        // Best-effort restore so preview AF resumes cleanly.
      }
      try {
        await target.setExposureMode(ExposureMode.auto);
      } catch (_) {
        // Best-effort restore so preview AE resumes cleanly.
      }
    }
  }
}
