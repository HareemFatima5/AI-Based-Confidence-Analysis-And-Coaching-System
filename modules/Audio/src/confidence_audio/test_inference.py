import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from confidence_audio.inference import predict_audio


if len(sys.argv) < 2:
    print("Usage: python test_inference.py audio.wav")
    sys.exit(1)


audio_path = sys.argv[1]


print("\n" + "=" * 60)
print("TEST 1: STANDARD INFERENCE")
print("=" * 60)

standard_result = predict_audio(
    audio_path,
    allow_development_model=False,
    use_whisper=True,
)

print(
    json.dumps(
        standard_result,
        indent=4,
        allow_nan=False,
    )
)


print("\n" + "=" * 60)
print("TEST 2: EXPERIMENTAL INFERENCE")
print("=" * 60)

experimental_result = predict_audio(
    audio_path,
    allow_development_model=True,
    use_whisper=True,
)

print(
    json.dumps(
        experimental_result,
        indent=4,
        allow_nan=False,
    )
)


output = {
    "standard_inference": standard_result,
    "experimental_inference": experimental_result,
}

output_path = ROOT / "inference_test_results.json"

output_path.write_text(
    json.dumps(
        output,
        indent=4,
        allow_nan=False,
    ),
    encoding="utf-8",
)

print(f"\nResults saved to: {output_path}")