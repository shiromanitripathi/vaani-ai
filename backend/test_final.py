
"""
VAANI AI - FINAL INTEGRATION TEST

Tests all four compression modes through FastAPI.

Checks:
1. Compression request succeeds
2. Actual bitrate meets the selected budget
3. Compressed file can be downloaded
4. Independent decompression succeeds
5. Reconstructed audio is valid
6. Audio duration is preserved

Start the backend before running this script.
"""

from pathlib import Path

import requests
import soundfile as sf


BASE = Path(__file__).resolve().parent.parent

API = "http://127.0.0.1:8000"

TEST_AUDIO = (
    BASE / "dataset/test/hindi/hindi_00006.wav"
)

OUTPUT = BASE / "outputs/final_validation"

BITRATES = [2, 4, 8, 16]


def send_file(endpoint, file_path, bitrate=None):
    """Upload one file to the backend."""

    with open(file_path, "rb") as file:
        data = None

        if bitrate is not None:
            data = {"bitrate": str(bitrate)}

        response = requests.post(
            API + endpoint,
            files={"file": file},
            data=data,
            timeout=180
        )

    if not response.ok:
        raise RuntimeError(
            f"API error {response.status_code}: "
            f"{response.text}"
        )

    return response.json()


def download_file(url, destination):
    """Download a generated audio or VAI file."""

    response = requests.get(
        API + url,
        timeout=30
    )

    response.raise_for_status()

    destination.write_bytes(response.content)


def test_mode(bitrate):
    """Test compression and decompression."""

    print("\n" + "=" * 45)
    print(f"TESTING {bitrate} KBPS")
    print("=" * 45)

    folder = OUTPUT / f"{bitrate}kbps"
    folder.mkdir(parents=True, exist_ok=True)

    # Step 1: Compress the test recording.
    result = send_file(
        "/api/process",
        TEST_AUDIO,
        bitrate
    )

    actual = result["actual_bitrate_kbps"]

    assert actual <= bitrate + 1e-9, (
        f"Bitrate exceeds {bitrate} kbps"
    )

    print("Compression: PASS")
    print("Measured bitrate:", round(actual, 3))
    print(
        "Compression ratio:",
        round(result["compression_ratio"], 2)
    )

    # Step 2: Download the compressed file.
    compressed = folder / "compressed.vai"

    download_file(
        result["compressed_file_url"],
        compressed
    )

    assert compressed.stat().st_size == (
        result["compressed_size_bytes"]
    )

    print("VAI download: PASS")

    # Step 3: Decode the downloaded file.
    decoded_result = send_file(
        "/api/decode",
        compressed
    )

    reconstructed = folder / "reconstructed.wav"

    download_file(
        decoded_result["reconstructed_audio_url"],
        reconstructed
    )

    print("Independent decompression: PASS")

    # Step 4: Validate reconstructed WAV.
    audio, sample_rate = sf.read(
        reconstructed
    )

    assert sample_rate == 16000
    assert len(audio) > 0
    assert audio.ndim == 1

    duration = len(audio) / sample_rate

    assert abs(
        duration - result["duration_seconds"]
    ) < 0.001

    print("Audio validation: PASS")
    print("Duration:", round(duration, 3), "seconds")

    return {
        "bitrate": bitrate,
        "actual": actual,
        "status": "PASS"
    }


def main():
    print("VAANI AI - FINAL REGRESSION TEST")

    if not TEST_AUDIO.is_file():
        raise FileNotFoundError(TEST_AUDIO)

    response = requests.get(
        API + "/api/health",
        timeout=10
    )

    response.raise_for_status()

    health = response.json()

    print("Backend status:", health["status"])
    print("Available modes:", health["bitrates"])

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    for bitrate in BITRATES:
        try:
            result = test_mode(bitrate)
            results.append(result)

        except Exception as error:
            print("TEST FAILED:", error)

            results.append({
                "bitrate": bitrate,
                "actual": None,
                "status": "FAIL"
            })

    print("\n" + "=" * 45)
    print("FINAL TEST SUMMARY")
    print("=" * 45)

    for result in results:
        print(
            f"{result['bitrate']} kbps: "
            f"{result['status']}"
        )

    passed = sum(
        result["status"] == "PASS"
        for result in results
    )

    print(f"\nPassed: {passed}/{len(results)}")

    if passed == len(results):
        print("ALL FOUR MODES VERIFIED!")
    else:
        print("Some modes need investigation.")

    print("Results saved in:", OUTPUT)


if __name__ == "__main__":
    main()
