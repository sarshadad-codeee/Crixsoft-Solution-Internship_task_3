import cv2
import argparse

# Helper function to detect faces and return the annotated frame and bounding boxes
def getFaceBox(net, frame, conf_threshold=0.7):
    frame_opencv_dnn = frame.copy()
    frame_height = frame_opencv_dnn.shape[0]
    frame_width = frame_opencv_dnn.shape[1]
    blob = cv2.dnn.blobFromImage(frame_opencv_dnn, 1.0, (300, 300), (104.0, 177.0, 123.0), True, False)
    net.setInput(blob)
    detections = net.forward()
    bboxes = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf_threshold:
            x1 = int(detections[0, 0, i, 3] * frame_width)
            y1 = int(detections[0, 0, i, 4] * frame_height)
            x2 = int(detections[0, 0, i, 5] * frame_width)
            y2 = int(detections[0, 0, i, 6] * frame_height)
            bboxes.append([x1, y1, x2, y2])
            cv2.rectangle(frame_opencv_dnn, (x1, y1), (x2, y2), (0, 255, 0), int(round(frame_height / 150)), 8)
    return frame_opencv_dnn, bboxes

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real‑time age and gender estimation using OpenCV DNN.")
    parser.add_argument("--faceProto", default="opencv_face_detector.pbtxt", help="Path to .pbtxt file with face detector configuration.")
    parser.add_argument("--faceModel", default="opencv_face_detector_uint8.pb", help="Path to .pb file with face detector weights.")
    parser.add_argument("--ageProto", default="age_deploy.prototxt", help="Path to age network prototxt.")
    parser.add_argument("--ageModel", default="age_net.caffemodel", help="Path to age network caffemodel.")
    parser.add_argument("--genderProto", default="gender_deploy.prototxt", help="Path to gender network prototxt.")
    parser.add_argument("--genderModel", default="gender_net.caffemodel", help="Path to gender network caffemodel.")
    parser.add_argument("--video", default="", help="Path to video file. If omitted, webcam is used.")
    args = parser.parse_args()

    # Load DNN models
    face_net = cv2.dnn.readNetFromTensorflow(args.faceModel, args.faceProto)
    age_net = cv2.dnn.readNetFromCaffe(args.ageProto, args.ageModel)
    gender_net = cv2.dnn.readNetFromCaffe(args.genderProto, args.genderModel)

    # Model settings
    MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
    age_list = ['(0-2)', '(4-6)', '(8-12)', '(15-20)', '(25-32)', '(38-43)', '(48-53)', '(60-100)']
    gender_list = ['Male', 'Female']

    # Video source
    cap = cv2.VideoCapture(0 if args.video == "" else args.video)
    padding = 20

    while True:
        has_frame, frame = cap.read()
        if not has_frame:
            break
        # Detect faces
        annotated_frame, face_boxes = getFaceBox(face_net, frame)
        if not face_boxes:
            cv2.imshow("Age Gender Demo", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue
        for box in face_boxes:
            x1, y1, x2, y2 = box
            # Extract face ROI with padding
            face = frame[max(0, y1 - padding):min(y2 + padding, frame.shape[0] - 1),
                         max(0, x1 - padding):min(x2 + padding, frame.shape[1] - 1)]
            blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)
            # Gender prediction
            gender_net.setInput(blob)
            gender_preds = gender_net.forward()
            gender = gender_list[gender_preds[0].argmax()]
            # Age prediction
            age_net.setInput(blob)
            age_preds = age_net.forward()
            age = age_list[age_preds[0].argmax()]
            label = f"{gender}, {age}"
            cv2.putText(annotated_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.imshow("Age Gender Demo", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
