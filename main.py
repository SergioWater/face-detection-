import cv2 as cv
from open_camera import Camera
from face_detection import FaceDetection

if __name__ == "__main__":
    my_cam = Camera()
    detect_faces = FaceDetection()

    if not my_cam.cap.isOpened():
        print("Cannot open camera")
        exit()

    while True:
        ret, frame = my_cam.cap.read()

        if not ret:
            print("Can't receive frame. Exiting...")
            break

        output = detect_faces.detect_faces(frame)
        cv.imshow("Face Detection", output)

        if cv.waitKey(1) & 0xFF == ord("q"):
            break

    my_cam.cap.release()
    cv.destroyAllWindows()
