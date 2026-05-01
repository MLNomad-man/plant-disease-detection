import cv2
from ultralytics import YOLO
import os

model = YOLO('best.pt')
print("Model loaded. Press SPACE to scan. Press Q to quit.")

MIN_CONFIDENCE = 0.40

DISEASE_INFO = {
    'Apple___Apple_scab':                                    {'display': 'Apple Scab',                    'cure': 'Apply captan or myclobutanil fungicide. Remove infected leaves.'},
    'Apple___Black_rot':                                     {'display': 'Apple Black Rot',               'cure': 'Prune diseased wood. Apply copper-based fungicide.'},
    'Apple___Cedar_apple_rust':                              {'display': 'Apple Cedar Rust',              'cure': 'Apply myclobutanil at bud break. Use rust-resistant varieties.'},
    'Apple___healthy':                                       {'display': 'Healthy Apple',                 'cure': 'Plant looks healthy. Maintain regular watering.'},
    'Blueberry___healthy':                                   {'display': 'Healthy Blueberry',             'cure': 'Plant looks healthy. Keep soil pH between 4.5 and 5.5.'},
    'Cherry_(including_sour)___Powdery_mildew':              {'display': 'Cherry Powdery Mildew',         'cure': 'Apply sulfur-based fungicide. Improve air circulation by pruning.'},
    'Cherry_(including_sour)___healthy':                     {'display': 'Healthy Cherry',                'cure': 'Plant looks healthy. Continue current care routine.'},
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot':    {'display': 'Corn Gray Leaf Spot',           'cure': 'Apply strobilurin fungicide. Practice crop rotation.'},
    'Corn_(maize)___Common_rust_':                           {'display': 'Corn Common Rust',              'cure': 'Apply propiconazole fungicide early. Use rust-resistant hybrids.'},
    'Corn_(maize)___Northern_Leaf_Blight':                   {'display': 'Corn Northern Leaf Blight',     'cure': 'Apply fungicide at early tasseling. Rotate crops.'},
    'Corn_(maize)___healthy':                                {'display': 'Healthy Corn',                  'cure': 'Plant looks healthy. Maintain nitrogen levels and moisture.'},
    'Grape___Black_rot':                                     {'display': 'Grape Black Rot',               'cure': 'Apply mancozeb fungicide. Remove mummified berries.'},
    'Grape___Esca_(Black_Measles)':                          {'display': 'Grape Esca Black Measles',      'cure': 'Prune infected wood. Apply wound sealants. No chemical cure.'},
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)':            {'display': 'Grape Leaf Blight',             'cure': 'Apply copper fungicide. Improve canopy airflow.'},
    'Grape___healthy':                                       {'display': 'Healthy Grape',                 'cure': 'Plant looks healthy. Continue regular pruning.'},
    'Orange___Haunglongbing_(Citrus_greening)':              {'display': 'Citrus Greening Disease',       'cure': 'No cure. Remove infected tree. Control psyllid insects.'},
    'Peach___Bacterial_spot':                                {'display': 'Peach Bacterial Spot',          'cure': 'Apply copper bactericide. Use resistant varieties.'},
    'Peach___healthy':                                       {'display': 'Healthy Peach',                 'cure': 'Plant looks healthy. Maintain regular thinning and pruning.'},
    'Pepper,_bell___Bacterial_spot':                         {'display': 'Bell Pepper Bacterial Spot',    'cure': 'Apply copper hydroxide. Rotate crops annually.'},
    'Pepper,_bell___healthy':                                {'display': 'Healthy Bell Pepper',           'cure': 'Plant looks healthy. Maintain consistent watering.'},
    'Potato___Early_blight':                                 {'display': 'Potato Early Blight',           'cure': 'Apply chlorothalonil fungicide. Remove infected debris.'},
    'Potato___Late_blight':                                  {'display': 'Potato Late Blight',            'cure': 'Apply metalaxyl immediately. Destroy infected plants.'},
    'Potato___healthy':                                      {'display': 'Healthy Potato',                'cure': 'Plant looks healthy. Ensure proper hilling and moisture.'},
    'Raspberry___healthy':                                   {'display': 'Healthy Raspberry',             'cure': 'Plant looks healthy. Maintain cane management and pruning.'},
    'Soybean___healthy':                                     {'display': 'Healthy Soybean',               'cure': 'Plant looks healthy. Maintain row spacing and weed control.'},
    'Squash___Powdery_mildew':                               {'display': 'Squash Powdery Mildew',         'cure': 'Apply potassium bicarbonate. Remove infected leaves.'},
    'Strawberry___Leaf_scorch':                              {'display': 'Strawberry Leaf Scorch',        'cure': 'Apply captan fungicide. Remove infected leaves promptly.'},
    'Strawberry___healthy':                                  {'display': 'Healthy Strawberry',            'cure': 'Plant looks healthy. Maintain runner management and mulching.'},
    'Tomato___Bacterial_spot':                               {'display': 'Tomato Bacterial Spot',         'cure': 'Apply copper bactericide. Rotate crops and remove plant debris.'},
    'Tomato___Early_blight':                                 {'display': 'Tomato Early Blight',           'cure': 'Apply chlorothalonil fungicide. Remove lower infected leaves.'},
    'Tomato___Late_blight':                                  {'display': 'Tomato Late Blight',            'cure': 'Apply metalaxyl immediately. Remove and destroy infected plants.'},
    'Tomato___Leaf_Mold':                                    {'display': 'Tomato Leaf Mold',              'cure': 'Improve ventilation. Apply mancozeb. Reduce humidity.'},
    'Tomato___Septoria_leaf_spot':                           {'display': 'Tomato Septoria Leaf Spot',     'cure': 'Apply chlorothalonil regularly. Avoid wetting leaves.'},
    'Tomato___Spider_mites Two-spotted_spider_mite':         {'display': 'Tomato Spider Mites',           'cure': 'Apply abamectin miticide. Spray with strong water jets.'},
    'Tomato___Target_Spot':                                  {'display': 'Tomato Target Spot',            'cure': 'Apply azoxystrobin fungicide. Ensure good air circulation.'},
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus':                {'display': 'Tomato Yellow Leaf Curl Virus', 'cure': 'No cure. Control whiteflies immediately. Remove infected plants.'},
    'Tomato___Tomato_mosaic_virus':                          {'display': 'Tomato Mosaic Virus',           'cure': 'No cure. Remove infected plants. Disinfect all tools.'},
    'Tomato___healthy':                                      {'display': 'Healthy Tomato',                'cure': 'Plant looks healthy. Maintain consistent watering.'},
}

def draw_text_box(frame, lines):
    font, padding, line_h, box_w = cv2.FONT_HERSHEY_SIMPLEX, 10, 26, 630
    box_h  = padding * 2 + line_h * len(lines)
    overlay = frame.copy()
    cv2.rectangle(overlay, (5, 5), (5 + box_w, 5 + box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (padding + 5, padding + 5 + line_h * (i + 1)),
                    font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

def wrap_text(text, max_chars=75):
    words, lines, current = text.split(), [], ""
    for word in words:
        if len(current) + len(word) + 1 <= max_chars:
            current += (" " if current else "") + word
        else:
            lines.append(current); current = word
    if current: lines.append(current)
    return lines

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    exit()

result_lines = ["Point camera at a leaf  |  SPACE = scan  |  Q = quit"]

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w  = frame.shape[:2]
    cx, cy, box = w // 2, h // 2, 220
    cv2.rectangle(frame, (cx-box, cy-box), (cx+box, cy+box), (0, 255, 0), 2)
    cv2.putText(frame, "Place leaf inside the box", (cx-110, cy-box-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    draw_text_box(frame, result_lines)
    cv2.imshow("Plant Disease Detector", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord(' '):
        print("Scanning...")
        result_lines = ["Scanning... please wait"]
        cv2.imwrite('scan_frame.jpg', frame)
        results = model('scan_frame.jpg', verbose=False)
        result  = results[0]
        if os.path.exists('scan_frame.jpg'):
            os.remove('scan_frame.jpg')

        if not result.boxes or len(result.boxes) == 0:
            result_lines = ["No leaf detected.", "Fill the green box and ensure good lighting."]
            print("No detection.")
        else:
            best_idx = result.boxes.conf.argmax().item()
            conf     = float(result.boxes.conf[best_idx].item())
            label    = model.names[int(result.boxes.cls[best_idx].item())]

            if conf < MIN_CONFIDENCE:
                result_lines = [f"Not clear enough ({conf*100:.1f}%). Try better lighting or move closer."]
                print(f"Low confidence: {conf*100:.1f}%")
            else:
                info       = DISEASE_INFO.get(label, {'display': label.replace('___',' - ').replace('_',' '), 'cure': 'Consult a local agronomist.'})
                is_healthy = 'healthy' in label.lower()
                status     = f"{'HEALTHY' if is_healthy else 'DISEASE'}  —  {info['display']}  ({conf*100:.1f}%)"
                result_lines = [status] + wrap_text(f"Cure: {info['cure']}")
                print(f"Result : {info['display']} | {conf*100:.1f}%")
                print(f"Cure   : {info['cure']}")

    elif key in (ord('q'), ord('Q')):
        print("Quitting.")
        break

cap.release()
cv2.destroyAllWindows()
