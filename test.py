import cv2
import numpy as np
import requests
import urllib3

# Suppress insecure HTTPS warnings since local IP cameras use self-signed certs
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

STREAM_URL = "https://10.182.235.30:4444/stream"
USERNAME = "thomas"
PASSWORD = "Thomas123?"


def start_stream():
    print("Connecting to camera...")
    try:
        response = requests.get(
            STREAM_URL,
            auth=(USERNAME, PASSWORD),
            stream=True,
            verify=False,
            timeout=10,
        )

        if response.status_code != 200:
            print(f"Failed to connect. Status Code: {response.status_code}")
            return

        print("Stream connected. Press 'q' to quit.")

        bytes_data = bytes()
        for chunk in response.iter_content(chunk_size=4096):
            bytes_data += chunk

            a = bytes_data.find(b"\xff\xd8")
            b = bytes_data.find(b"\xff\xd9")

            if a != -1 and b != -1:
                jpg = bytes_data[a : b + 2]
                bytes_data = bytes_data[b + 2 :]

                frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)

                if frame is not None:
                    cv2.imshow("CDPR Camera", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except requests.exceptions.RequestException as e:
        print(f"Network error: {e}")

    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    start_stream()
