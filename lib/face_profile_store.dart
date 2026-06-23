import 'dart:convert';
import 'package:shared_preferences/shared_preferences.dart';

/// A single known person: their name and their stored face embedding.
class FaceProfile {
  final String name;
  final List<double> embedding;

  FaceProfile({required this.name, required this.embedding});

  Map<String, dynamic> toJson() => {'name': name, 'embedding': embedding};

  factory FaceProfile.fromJson(Map<String, dynamic> json) {
    return FaceProfile(name: json['name'] as String, embedding: List<double>.from(json['embedding'] as List));
  }
}

/// Persists known face profiles locally so the app remembers people
/// across app restarts (not just within a single session).
class FaceProfileStore {
  static const _storageKey = 'saved_face_profiles';

  Future<List<FaceProfile>> loadAll() async {
    final prefs = await SharedPreferences.getInstance();
    final raw = prefs.getString(_storageKey);
    if (raw == null) return [];

    final List<dynamic> decoded = jsonDecode(raw);
    return decoded.map((e) => FaceProfile.fromJson(e as Map<String, dynamic>)).toList();
  }

  Future<void> saveAll(List<FaceProfile> profiles) async {
    final prefs = await SharedPreferences.getInstance();
    final encoded = jsonEncode(profiles.map((p) => p.toJson()).toList());
    await prefs.setString(_storageKey, encoded);
  }

  Future<void> addProfile(FaceProfile profile) async {
    final current = await loadAll();
    current.add(profile);
    await saveAll(current);
  }

  Future<void> clearAll() async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.remove(_storageKey);
  }
}
