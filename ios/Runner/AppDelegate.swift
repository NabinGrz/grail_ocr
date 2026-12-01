import Flutter
import UIKit
import Vision

@main
@objc class AppDelegate: FlutterAppDelegate, FlutterImplicitEngineDelegate {
  private let visionQueue = DispatchQueue(
    label: "com.ebpearls.grail_ocr.apple_vision",
    qos: .userInitiated
  )

  override func application(
    _ application: UIApplication,
    didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]?
  ) -> Bool {
    return super.application(application, didFinishLaunchingWithOptions: launchOptions)
  }

  func didInitializeImplicitFlutterEngine(_ engineBridge: FlutterImplicitEngineBridge) {
    GeneratedPluginRegistrant.register(with: engineBridge.pluginRegistry)

    let channel = FlutterMethodChannel(
      name: "com.app/apple_vision_scanner",
      binaryMessenger: engineBridge.applicationRegistrar.binaryMessenger
    )
    channel.setMethodCallHandler { [weak self] call, result in
      self?.handleVisionCall(call, result: result)
    }
  }

  private func handleVisionCall(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
    guard let args = call.arguments as? [String: Any] else {
      result(FlutterError(
        code: "INVALID_ARGUMENTS",
        message: "Expected dictionary arguments.",
        details: nil
      ))
      return
    }

    let handler: VNImageRequestHandler
    if let grayTypedData = args["grayBytes"] as? FlutterStandardTypedData,
       let width = args["width"] as? Int,
       let height = args["height"] as? Int,
       width > 0,
       height > 0,
       grayTypedData.data.count >= width * height,
       let cgImage = makeGrayCGImage(data: grayTypedData.data, width: width, height: height) {
      handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    } else if let typedData = args["imageBytes"] as? FlutterStandardTypedData {
      handler = VNImageRequestHandler(data: typedData.data, options: [:])
    } else {
      result(FlutterError(
        code: "INVALID_ARGUMENTS",
        message: "Expected 'grayBytes' (with width/height) or 'imageBytes'.",
        details: nil
      ))
      return
    }

    switch call.method {
    case "recognizeText":
      recognizeText(handler: handler, result: result)
    case "detectBarcodes":
      detectBarcodes(handler: handler, result: result)
    default:
      result(FlutterMethodNotImplemented)
    }
  }

  private func makeGrayCGImage(data: Data, width: Int, height: Int) -> CGImage? {
    let requiredBytes = width * height
    let slice = data.prefix(requiredBytes)
    guard let provider = CGDataProvider(data: slice as CFData) else {
      return nil
    }
    return CGImage(
      width: width,
      height: height,
      bitsPerComponent: 8,
      bitsPerPixel: 8,
      bytesPerRow: width,
      space: CGColorSpaceCreateDeviceGray(),
      bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
      provider: provider,
      decode: nil,
      shouldInterpolate: false,
      intent: .defaultIntent
    )
  }

  private func recognizeText(
    handler: VNImageRequestHandler,
    result: @escaping FlutterResult
  ) {
    visionQueue.async {
      let request = VNRecognizeTextRequest()
      request.recognitionLevel = .accurate
      request.usesLanguageCorrection = false
      request.recognitionLanguages = ["en-US"]

      do {
        try handler.perform([request])
        let blocks: [[String: Any]] = (request.results ?? []).compactMap { observation in
          guard let candidate = observation.topCandidates(1).first else {
            return nil
          }
          let box = observation.boundingBox
          let left = max(0.0, min(1.0, Double(box.origin.x)))
          let top = max(0.0, min(1.0, 1.0 - Double(box.origin.y) - Double(box.size.height)))
          let width = max(0.0, min(1.0 - left, Double(box.size.width)))
          let height = max(0.0, min(1.0 - top, Double(box.size.height)))
          return [
            "text": candidate.string,
            "left": left,
            "top": top,
            "width": width,
            "height": height,
            "confidence": Double(candidate.confidence),
          ]
        }
        DispatchQueue.main.async {
          result(blocks)
        }
      } catch {
        DispatchQueue.main.async {
          result(FlutterError(
            code: "VISION_OCR_FAILED",
            message: error.localizedDescription,
            details: nil
          ))
        }
      }
    }
  }

  private func detectBarcodes(handler: VNImageRequestHandler, result: @escaping FlutterResult) {
    visionQueue.async {
      let request = VNDetectBarcodesRequest()
      request.symbologies = [.qr, .code128, .code39]

      do {
        try handler.perform([request])
        let payloads = (request.results ?? []).compactMap { $0.payloadStringValue }
        DispatchQueue.main.async {
          result(payloads)
        }
      } catch {
        DispatchQueue.main.async {
          result(FlutterError(
            code: "VISION_BARCODE_FAILED",
            message: error.localizedDescription,
            details: nil
          ))
        }
      }
    }
  }
}
