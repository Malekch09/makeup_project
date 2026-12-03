import cv2

cap = cv2.VideoCapture(0)  # 0 = your default webcam

while True:
    ok, frame = cap.read()
    if not ok:
        print("Can't read the webcam")
        break

    frame = cv2.flip(frame, 1)  # mirror, like a selfie
    cv2.imshow("Webcam", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):  # press q to quit
        break

cap.release()
cv2.destroyAllWindows()