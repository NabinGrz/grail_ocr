import 'package:flutter/material.dart';
import 'package:flutter_bloc/flutter_bloc.dart';

import '../core/di/injection.dart';
import '../features/scanner/presentation/bloc/scanner_cubit.dart';
import '../features/scanner/presentation/pages/scanner_page.dart';

class GrailOcrApp extends StatelessWidget {
  const GrailOcrApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Grail OCR',
      debugShowCheckedModeBanner: false,
      theme: ThemeData.dark(useMaterial3: true),
      home: BlocProvider<ScannerCubit>(
        create: (_) => getIt<ScannerCubit>(),
        child: const ScannerPage(),
      ),
    );
  }
}
