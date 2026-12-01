import 'package:flutter/material.dart';

import 'src/app/app.dart';
import 'src/core/di/injection.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  configureDependencies();
  runApp(const GrailOcrApp());
}
