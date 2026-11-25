"""Start the existing Flask app with CPU settings for local testing."""
import os


def main():
    # Set these before importing the app and its numerical libraries.
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")

    from main import app
    from settings import Settings

    print("로컬 응답 모델을 준비하고 있어요.", flush=True)
    # The greeting exercises NER without document retrieval or a provider call.
    with app.test_client() as client:
        response = client.post("/answer", json={"question_1": "안녕"})
        if response.status_code != 200:
            raise SystemExit(f"모델 준비 요청이 실패했어요. HTTP {response.status_code}")

    config = Settings.from_env()
    app.run(host="127.0.0.1", port=config.port, debug=config.debug, use_reloader=False)


if __name__ == "__main__":
    main()
