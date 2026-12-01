
import cv2
import numpy as np

def detect_and_classify(image, detector, classifier, class_names):
    annotated_image = image.copy()
    predictions = []

    results = detector.predict(source=image, conf=0.05, verbose=False)

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())

        h, w = image.shape[:2]
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)

        crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        resized = cv2.resize(crop, (64, 64))
        normalized = resized.astype("float32") / 255.0

        output = classifier.predict(
            np.expand_dims(normalized, axis=0),
            verbose=0
        )[0]

        class_index = int(np.argmax(output))
        predicted_class = class_names[class_index]
        confidence = float(output[class_index])

        predictions.append({
            "class": predicted_class,
            "confidence": confidence,
            "yolo_confidence": float(box.conf[0].item()),
            "alert": "Caution: Follow the traffic sign."
        })

        label = f"{predicted_class} {confidence:.2f}"

        cv2.rectangle(
            annotated_image,
            (x1, y1), (x2, y2),
            (0, 255, 0), 2
        )

        cv2.putText(
            annotated_image,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

    return annotated_image, predictions
