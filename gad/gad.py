import cv2
import argparse

# Privacy-focused face highlighting function
def extract_faces(net, frame, conf_threshold=0.7):
    frame_height, frame_width = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [104, 117, 123], True, False)

    net.setInput(blob)
    detections = net.forward()
    faces = []

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf_threshold:
            x1 = int(detections[0, 0, i, 3] * frame_width)
            y1 = int(detections[0, 0, i, 4] * frame_height)
            x2 = int(detections[0, 0, i, 5] * frame_width)
            y2 = int(detections[0, 0, i, 6] * frame_height)
            face_img = frame[max(0, y1):min(y2, frame_height), max(0, x1):min(x2, frame_width)]
            faces.append(face_img)

    return faces

# Anonymize face by pixelation
def anonymize_face(face_img, factor=10):
    (h, w) = face_img.shape[:2]
    small_face = cv2.resize(face_img, (w // factor, h // factor), interpolation=cv2.INTER_LINEAR)
    anonymized_face = cv2.resize(small_face, (w, h), interpolation=cv2.INTER_NEAREST)
    return anonymized_face

# Main execution block
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Privacy-focused age and gender detection.")
    parser.add_argument('--image', help='Path to input image or leave empty for webcam', default='')
    args = parser.parse_args()

    face_proto = "opencv_face_detector.pbtxt"
    face_model = "opencv_face_detector_uint8.pb"
    age_proto = "age_deploy.prototxt"
    age_model = "age_net.caffemodel"
    gender_proto = "gender_deploy.prototxt"
    gender_model = "gender_net.caffemodel"

    MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
    age_list = ['(0-2)', '(4-6)', '(8-12)', '(15-20)', '(21-32)', '(38-43)', '(48-53)', '(60-100)']
    gender_list = ['Male', 'Female']

    face_net = cv2.dnn.readNet(face_model, face_proto)
    age_net = cv2.dnn.readNet(age_model, age_proto)
    gender_net = cv2.dnn.readNet(gender_model, gender_proto)

    video = cv2.VideoCapture(args.image if args.image else 0)

    while cv2.waitKey(1) < 0:
        has_frame, frame = video.read()
        if not has_frame:
            break

        faces = extract_faces(face_net, frame)

        if not faces:
            print("No face detected")
            continue

        for face in faces:
            blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)

            # Gender Prediction
            gender_net.setInput(blob)
            gender_preds = gender_net.forward()
            gender = gender_list[gender_preds[0].argmax()]

            # Age Prediction
            age_net.setInput(blob)
            age_preds = age_net.forward()
            age = age_list[age_preds[0].argmax()]

            print(f"Gender: {gender}, Age: {age}")

            anonymized = anonymize_face(face)
            cv2.imshow("Anonymized Face", anonymized)
            cv2.waitKey(0)

        del frame

    video.release()
    cv2.destroyAllWindows()

