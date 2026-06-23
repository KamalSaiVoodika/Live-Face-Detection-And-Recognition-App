import 'dart:math';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

/// Generates a numeric "fingerprint" (embedding) for a cropped face image
/// using a pretrained MobileFaceNet TFLite model. Two embeddings of the
/// same person's face will be close together in vector space; embeddings
/// of different people will be far apart.
class FaceEmbeddingService {
  Interpreter? _interpreter;
  static const int _inputSize = 112; // MobileFaceNet expects 112x112 input
  static const int _embeddingSize = 192;

  bool get isLoaded => _interpreter != null;

  Future<void> loadModel() async {
    _interpreter = await Interpreter.fromAsset(
      'assets/mobilefacenet.tflite',
    );
  }

  /// Converts a cropped face image into a normalized input tensor,
  /// runs inference, and returns the 192-dim embedding vector.
  List<double> getEmbedding(img.Image faceImage) {
    if (_interpreter == null) {
      throw Exception('Model not loaded. Call loadModel() first.');
    }

    final resized = img.copyResize(
      faceImage,
      width: _inputSize,
      height: _inputSize,
    );

    // Normalize pixel values to [-1, 1], which is what MobileFaceNet expects
    final input = List.generate(
      1,
      (_) => List.generate(
        _inputSize,
        (y) => List.generate(_inputSize, (x) {
          final pixel = resized.getPixel(x, y);
          return [
            (pixel.r / 127.5) - 1.0,
            (pixel.g / 127.5) - 1.0,
            (pixel.b / 127.5) - 1.0,
          ];
        }),
      ),
    );

    final output = List.generate(
      1,
      (_) => List.filled(_embeddingSize, 0.0),
    );

    _interpreter!.run(input, output);

    return List<double>.from(output[0]);
  }

  /// Cosine similarity between two embeddings.
  /// Closer to 1.0 means the faces are more likely the same person.
  double cosineSimilarity(List<double> a, List<double> b) {
    double dot = 0, normA = 0, normB = 0;
    for (int i = 0; i < a.length; i++) {
      dot += a[i] * b[i];
      normA += a[i] * a[i];
      normB += b[i] * b[i];
    }
    if (normA == 0 || normB == 0) return 0;
    return dot / (sqrt(normA) * sqrt(normB));
  }

  void close() {
    _interpreter?.close();
  }
}