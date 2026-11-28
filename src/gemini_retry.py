import time
import random

from google.genai import errors


FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite"
]


def generate_with_retry(
    client,
    max_attempts=2,
    **kwargs
):

    primary_model = kwargs.pop(
        "model",
        FALLBACK_MODELS[0]
    )

    models = list(dict.fromkeys(
        [primary_model] + FALLBACK_MODELS
    ))

    retryable_codes = {
        429, 500, 502, 503, 504
    }

    last_error = None

    for model in models:

        print(
            f"\nTrying Gemini model: {model}",
            flush=True
        )

        for attempt in range(1, max_attempts + 1):

            try:

                print(
                    f"Attempt {attempt}/{max_attempts}",
                    flush=True
                )

                response = client.models.generate_content(
                    model=model,
                    **kwargs
                )

                print(
                    f"Gemini success: {model}",
                    flush=True
                )

                return response

            except errors.APIError as error:

                last_error = error

                if error.code == 404:

                    print(
                        f"Model unavailable: {model}",
                        flush=True
                    )

                    break

                if error.code not in retryable_codes:
                    raise

                print(
                    f"Gemini error {error.code}: {model}",
                    flush=True
                )

                if attempt < max_attempts:

                    delay = 5 * (2 ** (attempt - 1))
                    delay += random.uniform(0, 1)

                    print(
                        f"Retrying in {delay:.1f}s...",
                        flush=True
                    )

                    time.sleep(delay)

        print(
            "Switching to next fallback model...",
            flush=True
        )

    raise RuntimeError(
        "All configured Gemini models failed. "
        "Please try again later."
    ) from last_error
