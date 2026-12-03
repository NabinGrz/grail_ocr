import 'package:camera/camera.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:grail_ocr/src/features/scanner/presentation/camera/camera_capture_session.dart';

class _FakeCameraFocusLockTarget implements CameraFocusLockTarget {
  final List<String> calls = <String>[];
  final List<Offset> focusPoints = <Offset>[];
  final List<Offset> exposurePoints = <Offset>[];
  final List<FocusMode> focusModes = <FocusMode>[];
  final List<ExposureMode> exposureModes = <ExposureMode>[];

  bool throwOnFocusLock = false;
  bool throwOnExposureLock = false;
  bool throwOnPoint = false;

  @override
  Future<void> setFocusPoint(Offset point) async {
    calls.add('setFocusPoint');
    if (throwOnPoint) {
      throw CameraException('unsupported', 'AF point unsupported');
    }
    focusPoints.add(point);
  }

  @override
  Future<void> setExposurePoint(Offset point) async {
    calls.add('setExposurePoint');
    if (throwOnPoint) {
      throw CameraException('unsupported', 'AE point unsupported');
    }
    exposurePoints.add(point);
  }

  @override
  Future<void> setFocusMode(FocusMode mode) async {
    calls.add('setFocusMode:${mode.name}');
    if (mode == FocusMode.locked && throwOnFocusLock) {
      throw CameraException('unsupported', 'AF lock rejected');
    }
    focusModes.add(mode);
  }

  @override
  Future<void> setExposureMode(ExposureMode mode) async {
    calls.add('setExposureMode:${mode.name}');
    if (mode == ExposureMode.locked && throwOnExposureLock) {
      throw CameraException('unsupported', 'AE lock rejected');
    }
    exposureModes.add(mode);
  }
}

void main() {
  group('CameraCaptureSession.runWithFocusAndExposureLock', () {
    test('positions points, settles, locks, transitions Focusing... -> Capturing..., and restores auto on success', () async {
      final target = _FakeCameraFocusLockTarget();
      final statuses = <String>[];
      Duration? waitedDuration;

      final result = await CameraCaptureSession.runWithFocusAndExposureLock<String>(
        target: target,
        guideCenterPoint: const Offset(0.5, 0.45),
        enableLock: true,
        onStatusChanged: statuses.add,
        delay: (duration) async {
          waitedDuration = duration;
        },
        action: (lockResult) async {
          target.calls.add('action');
          expect(lockResult.afLockApplied, isTrue);
          expect(lockResult.aeLockApplied, isTrue);
          return 'photo_ok';
        },
      );

      expect(result, 'photo_ok');
      expect(statuses, ['Focusing...', 'Capturing...']);
      expect(waitedDuration, const Duration(milliseconds: kAfSettleMs));
      expect(target.focusPoints, [const Offset(0.5, 0.45)]);
      expect(target.exposurePoints, [const Offset(0.5, 0.45)]);
      expect(target.focusModes, [FocusMode.locked, FocusMode.auto]);
      expect(target.exposureModes, [ExposureMode.locked, ExposureMode.auto]);
      expect(
        target.calls,
        [
          'setFocusPoint',
          'setExposurePoint',
          'setFocusMode:locked',
          'setExposureMode:locked',
          'action',
          'setFocusMode:auto',
          'setExposureMode:auto',
        ],
      );
    });

    test('guarantees FocusMode.auto and ExposureMode.auto restore when action throws', () async {
      final target = _FakeCameraFocusLockTarget();

      await expectLater(
        () => CameraCaptureSession.runWithFocusAndExposureLock<void>(
          target: target,
          guideCenterPoint: const Offset(0.5, 0.5),
          enableLock: true,
          delay: (_) async {},
          action: (_) async {
            throw StateError('takePicture failed');
          },
        ),
        throwsStateError,
      );

      expect(target.focusModes, [FocusMode.locked, FocusMode.auto]);
      expect(target.exposureModes, [ExposureMode.locked, ExposureMode.auto]);
    });

    test('skips repositioning when a recent tap-to-focus exists within kTapFocusValidityMs', () async {
      final target = _FakeCameraFocusLockTarget();
      final now = DateTime(2026, 1, 1, 12, 0, 10);

      await CameraCaptureSession.runWithFocusAndExposureLock<void>(
        target: target,
        guideCenterPoint: const Offset(0.5, 0.5),
        enableLock: true,
        lastTapFocusAt: now.subtract(
          const Duration(milliseconds: kTapFocusValidityMs - 500),
        ),
        clock: () => now,
        delay: (_) async {},
        action: (_) async {},
      );

      expect(target.focusPoints, isEmpty);
      expect(target.exposurePoints, isEmpty);
      expect(target.focusModes, [FocusMode.locked, FocusMode.auto]);
      expect(target.exposureModes, [ExposureMode.locked, ExposureMode.auto]);

      // Expired tap-to-focus triggers guide-center repositioning again.
      final targetExpired = _FakeCameraFocusLockTarget();
      await CameraCaptureSession.runWithFocusAndExposureLock<void>(
        target: targetExpired,
        guideCenterPoint: const Offset(0.5, 0.5),
        enableLock: true,
        lastTapFocusAt: now.subtract(
          const Duration(milliseconds: kTapFocusValidityMs + 100),
        ),
        clock: () => now,
        delay: (_) async {},
        action: (_) async {},
      );

      expect(targetExpired.focusPoints, [const Offset(0.5, 0.5)]);
      expect(targetExpired.exposurePoints, [const Offset(0.5, 0.5)]);
    });

    test('continues capture if AF/AE locking or point metering throws', () async {
      final target = _FakeCameraFocusLockTarget()
        ..throwOnPoint = true
        ..throwOnFocusLock = true
        ..throwOnExposureLock = true;
      final statuses = <String>[];

      CaptureFocusLockResult? capturedLockResult;
      final result = await CameraCaptureSession.runWithFocusAndExposureLock<int>(
        target: target,
        guideCenterPoint: const Offset(0.5, 0.5),
        enableLock: true,
        onStatusChanged: statuses.add,
        delay: (_) async {},
        action: (lockResult) async {
          capturedLockResult = lockResult;
          return 42;
        },
      );

      expect(result, 42);
      expect(statuses, ['Focusing...', 'Capturing...']);
      expect(capturedLockResult?.afLockApplied, isFalse);
      expect(capturedLockResult?.aeLockApplied, isFalse);
      // Restores auto cleanly in finally even when locks threw.
      expect(target.focusModes, [FocusMode.auto]);
      expect(target.exposureModes, [ExposureMode.auto]);
    });

    test('enableLock=false kill-switch bypasses settle and locking cleanly and is default', () async {
      expect(kEnableAfAeLockOnCapture, isFalse);
      final target = _FakeCameraFocusLockTarget();
      final statuses = <String>[];

      await CameraCaptureSession.runWithFocusAndExposureLock<void>(
        target: target,
        guideCenterPoint: const Offset(0.5, 0.5),
        onStatusChanged: statuses.add,
        action: (lockResult) async {
          expect(lockResult.afLockApplied, isFalse);
          expect(lockResult.aeLockApplied, isFalse);
          expect(lockResult.focusDurationMs, 0);
        },
      );

      expect(statuses, ['Capturing...']);
      expect(target.calls, isEmpty);
    });
  });
}
