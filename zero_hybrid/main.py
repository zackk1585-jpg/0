import cv2
from modules.radar import Radar
from modules.auto_mask import update_blobs

def main():
    radar = Radar()

    print("DEBUG MODE (Q = STOP, NO FIRING)")

    while True:
        frame = radar.grab()

        result = radar.detect(frame)

        # 🔥 HANDLE ANY VERSION SAFELY
        if isinstance(result, tuple):
            if len(result) == 2:
                detections, mask = result
            elif len(result) == 3:
                detections, mask, _ = result
            else:
                detections = result[0]
                mask = result[1] if len(result) > 1 else frame
        else:
            detections = result
            mask = frame

        blobs, intersections, counts = update_blobs(detections)

        if radar.show(frame, blobs, intersections, counts, mask):
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()