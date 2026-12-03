import 'package:flutter/material.dart';

import 'src/app/app.dart';
import 'src/core/di/injection.dart';
//!! TILL THIS COMMIT I HAD VERY GOOD RESULT

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  configureDependencies();
  runApp(const GrailOcrApp());
}
