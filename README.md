# Live Face Recognition Demo (Flutter)

A Flutter application performing **real-time, on-device face recognition** using a live camera feed. New faces are automatically prompted to be named and saved; previously seen faces are recognized and labeled live on subsequent camera frames — a recognize-or-register cycle.

## Features

- **Live camera stream processing** — face detection and recognition run continuously on the live front-camera feed, not on single captured photos
- **On-device face detection** — Google ML Kit detects faces in each camera frame
- **On-device face embeddings** — a pretrained MobileFaceNet TFLite model converts each detected face into a 192-dimension numeric vector ("fingerprint")
- **Similarity-based recognition** — new embeddings are compared against all stored profiles using cosine similarity; a match above the threshold is recognized by name, otherwise labeled "Unknown"
- **Register-as-you-go flow** — when an unrecognized face is detected, the user can tap to name and save it; it will be recognized automatically in all future sessions
- **Persistent local storage** — known faces are saved locally and persist across app restarts

## Tech Stack

- **Flutter** & **Dart**
- **camera** — live camera stream access
- **google_mlkit_face_detection** — on-device face detection per frame
- **tflite_flutter** + **MobileFaceNet** — on-device face embedding generation
- **image** — raw camera frame (YUV/NV21) to RGB conversion and face cropping
- **shared_preferences** — local persistence of named face profiles

## How It Works (Recognize-or-Register Cycle)

1. The live camera stream is processed frame-by-frame
2. **Face Detection (ML Kit)** — locates a face in the current frame and returns its bounding box
3. **Cropping** — the face region is cropped out of the full camera frame
4. **Embedding (MobileFaceNet TFLite)** — the cropped face is converted into a 192-dim embedding vector
5. **Matching** — the new embedding is compared via cosine similarity against every previously saved profile
   - **Above threshold** → labeled with that person's name in real time
   - **Below threshold** → labeled "Unknown", with an option to name and save the face
6. Once saved, that person is part of the known set and will be recognized automatically on every future detection — completing the cycle

## Setup

1. Download a `mobilefacenet.tflite` model and place it at `assets/mobilefacenet.tflite`
2. Ensure camera permissions are set in `AndroidManifest.xml` / `Info.plist`
3. Run:
   ```bash
   flutter pub get
   flutter run
   ```
   (Must run on a **real device** — camera streaming does not work properly on most emulators)

## Why This Project

Built to gain genuine, hands-on experience with on-device computer vision beyond basic detection — specifically face *recognition* via custom embedding models, real-time camera stream processing, and vector similarity matching, which are core techniques behind real-world features like photo tagging, attendance systems, and personalized camera experiences.

## Known Limitations (Honest Notes)

- Recognition accuracy depends heavily on lighting, angle, and the chosen similarity threshold — this is a learning/demo implementation, not a production-grade biometric system
- Only the largest/first detected face per frame is processed for performance reasons; true multi-face recognition would need per-face embedding in parallel
- No liveness detection — a photo of a photo could currently be matched (a real production system would need anti-spoofing checks)
- YUV-to-RGB conversion is done manually in Dart for clarity; a production app would likely use a faster native/platform-channel implementation for better frame rates

## Possible Extensions

- Multi-face recognition per frame
- Liveness/anti-spoofing detection
- Cloud backup/sync of known profiles
- Confidence score display alongside the recognized name