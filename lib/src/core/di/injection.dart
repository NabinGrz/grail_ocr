import 'dart:io';

import 'package:get_it/get_it.dart';

import '../../features/scanner/data/vision/apple_vision_engine.dart';
import '../../features/scanner/data/vision/frame_preprocessor.dart';
import '../../features/scanner/data/vision/mlkit_vision_engine.dart';
import '../../features/scanner/domain/services/card_scan_pipeline.dart';
import '../../features/scanner/domain/services/on_device_vision_engine.dart';
import '../../features/scanner/domain/services/scan_consensus_tracker.dart';
import '../../features/scanner/presentation/bloc/scanner_cubit.dart';

final GetIt getIt = GetIt.instance;

void configureDependencies() {
  if (getIt.isRegistered<OnDeviceVisionEngine>()) {
    return;
  }

  getIt
    ..registerLazySingleton<OnDeviceVisionEngine>(
      () => Platform.isIOS ? AppleVisionEngine() : MlKitVisionEngine(),
    )
    ..registerLazySingleton<FramePreprocessor>(
      FramePreprocessor.new,
    )
    ..registerLazySingleton<CardScanPipeline>(
      () => CardScanPipeline(
        preprocessor: getIt<FramePreprocessor>(),
        visionEngine: getIt<OnDeviceVisionEngine>(),
      ),
    )
    ..registerFactory<ScanConsensusTracker>(
      ScanConsensusTracker.new,
    )
    ..registerFactory<ScannerCubit>(
      () => ScannerCubit(
        pipeline: getIt<CardScanPipeline>(),
        consensusTracker: getIt<ScanConsensusTracker>(),
      ),
    );
}
