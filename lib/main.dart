import 'dart:async';
import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:camera/camera.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:image/image.dart' as img;

import 'face_embedding_service.dart';
import 'face_profile_store.dart';

late List<CameraDescription> _availableCameras;

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  _availableCameras = await availableCameras();
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Live Face Recognition',
      theme: ThemeData(primarySwatch: Colors.purple, useMaterial3: true),
      home: const FaceRecognitionScreen(),
    );
  }
}

// Recognition similarity threshold — tune this based on testing.
// Higher = stricter matching (fewer false positives, more "Unknown" results).
const double _recognitionThreshold = 0.6;

class FaceRecognitionScreen extends StatefulWidget {
  const FaceRecognitionScreen({super.key});

  @override
  State<FaceRecognitionScreen> createState() => _FaceRecognitionScreenState();
}

class _FaceRecognitionScreenState extends State<FaceRecognitionScreen> {
  CameraController? _cameraController;
  final FaceDetector _faceDetector = FaceDetector(
    options: FaceDetectorOptions(
      performanceMode: FaceDetectorMode.fast,
      enableClassification: true, // smiling probability, eyes open probability
      enableLandmarks: true, // eyes, nose, mouth positions
      enableTracking: true,
    ),
  );
  final FaceEmbeddingService _embeddingService = FaceEmbeddingService();
  final FaceProfileStore _profileStore = FaceProfileStore();

  List<FaceProfile> _knownProfiles = [];
  List<Face> _currentFaces = [];
  String? _currentLabel; // Name shown over the detected face, or "Unknown"
  List<double>? _pendingEmbedding; // Embedding waiting to be named/saved

  bool _isProcessing = false;
  bool _isModelReady = false;

  @override
  void initState() {
    super.initState();
    _initialize();
  }

  Future<void> _initialize() async {
    await _embeddingService.loadModel();
    _knownProfiles = await _profileStore.loadAll();

    final frontCamera = _availableCameras.firstWhere((c) => c.lensDirection == CameraLensDirection.front, orElse: () => _availableCameras.first);

    //_cameraController = CameraController(frontCamera, ResolutionPreset.medium, enableAudio: false, imageFormatGroup: ImageFormatGroup.yuv420);

    _cameraController = CameraController(frontCamera, ResolutionPreset.medium, enableAudio: false, imageFormatGroup: ImageFormatGroup.nv21);

    await _cameraController!.initialize();

    setState(() => _isModelReady = true);

    _cameraController!.startImageStream(_processCameraImage);
  }

  Future<void> _processCameraImage(CameraImage cameraImage) async {
    /* if (_isProcessing) return;
    _isProcessing = true;

    try {
      final inputImage = _convertCameraImage(cameraImage);
      final faces = await _faceDetector.processImage(inputImage); */

    print("FRAME RECEIVED");

    if (_isProcessing) return;
    _isProcessing = true;

    try {
      print("START PROCESSING");

      final inputImage = _convertCameraImage(cameraImage);

      print("INPUT IMAGE CREATED");

      final faces = await _faceDetector.processImage(inputImage);

      print("FACES FOUND: ${faces.length}");

      if (faces.isNotEmpty) {
        final face = faces.first;
        final croppedFace = _cropFaceFromCameraImage(cameraImage, face);

        if (croppedFace != null) {
          final embedding = _embeddingService.getEmbedding(croppedFace);
          final match = _findBestMatch(embedding);

          setState(() {
            _currentFaces = faces;
            _pendingEmbedding = embedding;
            _currentLabel = match?.name ?? 'Unknown';
          });
        }

        /* setState(() {
          _currentFaces = faces;
          final embedding = _embeddingService.getEmbedding(cameraImage);
          final match = _findBestMatch(embedding);
          _currentLabel = "Face Detected";
        }); */
      } else {
        setState(() {
          _currentFaces = [];
          _currentLabel = null;
          _pendingEmbedding = null;
        });
      }
    } catch (e, stackTrace) {
      // TEMPORARY: print the real error so we can diagnose what's failing.
      // ignore: avoid_print
      print('FACE PROCESSING ERROR: $e');
      print(stackTrace);
    } finally {
      _isProcessing = false;
    }
  }

  /// Compares the live embedding against all stored profiles and returns
  /// the closest match if it's above the similarity threshold.
  FaceProfile? _findBestMatch(List<double> embedding) {
    FaceProfile? best;
    double bestScore = 0;

    for (final profile in _knownProfiles) {
      final score = _embeddingService.cosineSimilarity(embedding, profile.embedding);
      if (score > bestScore) {
        bestScore = score;
        best = profile;
      }
    }

    return bestScore >= _recognitionThreshold ? best : null;
  }

  /// Converts the raw camera stream frame into ML Kit's InputImage format.
  /*  InputImage _convertCameraImage(CameraImage image) {
    /* final bytes = _concatenatePlanes(image.planes);
    final rotation = InputImageRotationValue.fromRawValue(_cameraController!.description.sensorOrientation) ?? InputImageRotation.rotation0deg;

    print(
      "Sensor orientation: "
      "${_cameraController!.description.sensorOrientation}",
    );

    print("Format group: ${image.format.group}");
    print("Planes: ${image.planes.length}");
    print("Width: ${image.width}");
    print("Height: ${image.height}");

    return InputImage.fromBytes(
      bytes: bytes,
      metadata: InputImageMetadata(
        size: Size(image.width.toDouble(), image.height.toDouble()),
        rotation: rotation,
        format: InputImageFormat.yuv420,
        bytesPerRow: image.planes.first.bytesPerRow,
      ),
    ); */

    print("FORMAT: ${image.format.group}");
    print("PLANES: ${image.planes.length}");
    print("WIDTH: ${image.width}");
    print("HEIGHT: ${image.height}");

    final bytes = _concatenatePlanes(image.planes);

    return InputImage.fromBytes(
      bytes: bytes,
      metadata: InputImageMetadata(
        size: Size(image.width.toDouble(), image.height.toDouble()),
        rotation: InputImageRotation.rotation0deg,
        format: InputImageFormat.yuv420,
        bytesPerRow: image.planes.first.bytesPerRow,
      ),
    );
  } */

  InputImage _convertCameraImage(CameraImage image) {
    return InputImage.fromBytes(
      bytes: image.planes.first.bytes,
      metadata: InputImageMetadata(
        size: Size(image.width.toDouble(), image.height.toDouble()),
        rotation: InputImageRotationValue.fromRawValue(_cameraController!.description.sensorOrientation) ?? InputImageRotation.rotation0deg,
        format: InputImageFormat.nv21,
        bytesPerRow: image.planes.first.bytesPerRow,
      ),
    );
  }

  Uint8List _concatenatePlanes(List<Plane> planes) {
    final allBytes = <int>[];
    for (final plane in planes) {
      allBytes.addAll(plane.bytes);
    }
    return Uint8List.fromList(allBytes);
  }

  /// Crops the detected face's bounding box out of the full camera frame
  /// and converts it into an `image` package Image for the embedding model.
  img.Image? _cropFaceFromCameraImage(CameraImage cameraImage, Face face) {
    try {
      final convertedImage = _cameraImageToImage(cameraImage);
      final rect = face.boundingBox;

      final left = rect.left.clamp(0, convertedImage.width - 1).toInt();
      final top = rect.top.clamp(0, convertedImage.height - 1).toInt();
      final width = rect.width.clamp(1, convertedImage.width - left).toInt();
      final height = rect.height.clamp(1, convertedImage.height - top).toInt();

      return img.copyCrop(convertedImage, x: left, y: top, width: width, height: height);
    } catch (e) {
      //return null;

      print('FACE CROPPING ERROR: $e');
      //print(e.s);
      return null;
    }
  }

  /* img.Image _cameraImageToImage(CameraImage cameraImage) {
    // NV21/YUV420 -> RGB conversion for Android camera frames.
    final width = cameraImage.width;
    final height = cameraImage.height;
    final image = img.Image(width: width, height: height);

    final yPlane = cameraImage.planes[0].bytes;
    final uPlane = cameraImage.planes[1].bytes;
    final vPlane = cameraImage.planes[2].bytes;
    final yRowStride = cameraImage.planes[0].bytesPerRow;
    final uvRowStride = cameraImage.planes[1].bytesPerRow;
    final uvPixelStride = cameraImage.planes[1].bytesPerPixel ?? 1;

    for (int y = 0; y < height; y++) {
      for (int x = 0; x < width; x++) {
        final yIndex = y * yRowStride + x;
        final uvIndex = (y ~/ 2) * uvRowStride + (x ~/ 2) * uvPixelStride;

        final yValue = yPlane[yIndex];
        final uValue = uPlane[uvIndex];
        final vValue = vPlane[uvIndex];

        final r = (yValue + 1.370705 * (vValue - 128)).clamp(0, 255).toInt();
        final g = (yValue - 0.337633 * (uValue - 128) - 0.698001 * (vValue - 128)).clamp(0, 255).toInt();
        final b = (yValue + 1.732446 * (uValue - 128)).clamp(0, 255).toInt();

        image.setPixelRgb(x, y, r, g, b);
      }
    }

    return image;
  } */

  img.Image _cameraImageToImage(CameraImage cameraImage) {
    final width = cameraImage.width;
    final height = cameraImage.height;

    final img.Image image = img.Image(width: width, height: height);

    final Uint8List nv21 = cameraImage.planes[0].bytes;

    int yp = 0;

    for (int j = 0; j < height; j++) {
      int uvp = width * height + (j >> 1) * width;
      int u = 0;
      int v = 0;

      for (int i = 0; i < width; i++) {
        final y = (0xff & nv21[yp]) - 16;

        if ((i & 1) == 0) {
          v = (0xff & nv21[uvp++]) - 128;
          u = (0xff & nv21[uvp++]) - 128;
        }

        int y1192 = 1192 * (y < 0 ? 0 : y);

        int r = y1192 + 1634 * v;
        int g = y1192 - 833 * v - 400 * u;
        int b = y1192 + 2066 * u;

        r = r.clamp(0, 262143);
        g = g.clamp(0, 262143);
        b = b.clamp(0, 262143);

        image.setPixelRgb(i, j, (r >> 10) & 0xff, (g >> 10) & 0xff, (b >> 10) & 0xff);

        yp++;
      }
    }

    return image;
  }

  Future<void> _saveNewFace() async {
    if (_pendingEmbedding == null) return;

    final nameController = TextEditingController();

    final name = await showDialog<String>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('New face detected'),
        content: TextField(
          controller: nameController,
          autofocus: true,
          decoration: const InputDecoration(hintText: 'Enter their name'),
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(context), child: const Text('Cancel')),
          FilledButton(onPressed: () => Navigator.pop(context, nameController.text.trim()), child: const Text('Save')),
        ],
      ),
    );

    if (name == null || name.isEmpty) return;

    final profile = FaceProfile(name: name, embedding: _pendingEmbedding!);
    await _profileStore.addProfile(profile);

    setState(() {
      _knownProfiles.add(profile);
      _currentLabel = name;
    });
  }

  @override
  void dispose() {
    _cameraController?.dispose();
    _faceDetector.close();
    _embeddingService.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (!_isModelReady || _cameraController == null) {
      return const Scaffold(body: Center(child: CircularProgressIndicator()));
    }

    return Scaffold(
      appBar: AppBar(
        title: const Text('Live Face Recognition'),
        backgroundColor: Colors.purple.shade700,
        foregroundColor: Colors.white,
        actions: [
          Padding(
            padding: const EdgeInsets.only(right: 12),
            child: Center(child: Text('${_knownProfiles.length} known')),
          ),
        ],
      ),
      body: Stack(
        fit: StackFit.expand,
        children: [
          CameraPreview(_cameraController!),
          if (_currentLabel != null)
            Positioned(
              top: 24,
              left: 0,
              right: 0,
              child: Center(
                child: Container(
                  padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
                  decoration: BoxDecoration(color: _currentLabel == 'Unknown' ? Colors.orange.shade700 : Colors.green.shade700, borderRadius: BorderRadius.circular(20)),
                  child: Text(
                    _currentLabel!,
                    style: const TextStyle(color: Colors.white, fontWeight: FontWeight.bold, fontSize: 16),
                  ),
                ),
              ),
            ),
        ],
      ),
      floatingActionButton: _currentLabel == 'Unknown'
          ? FloatingActionButton.extended(onPressed: _saveNewFace, icon: const Icon(Icons.person_add), label: const Text('Save this face'))
          : null,
    );
  }
}
