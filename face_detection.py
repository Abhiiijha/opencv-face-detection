
import cv2

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Start webcam
camera = cv2.VideoCapture(0)

# Set camera resolution to 720p
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
print("Width :", camera.get(cv2.CAP_PROP_FRAME_WIDTH))
print("Height:", camera.get(cv2.CAP_PROP_FRAME_HEIGHT))

while True:
    ret, frame = camera.read()

    if not ret:
        print("Failed to access webcam.")
        break

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray_frame,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(30, 30)
    )

    for (x, y, width, height) in faces:
        cv2.rectangle(
            frame,
            (x, y),
            (x + width, y + height),
            (255, 0, 0),
            2
        )

    cv2.imshow("Face Detection - 720p", frame)

    if cv2.waitKey(40) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()