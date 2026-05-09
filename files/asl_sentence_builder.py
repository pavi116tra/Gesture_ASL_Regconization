import os
import sys
import time
import collections
import cv2
import numpy as np
from pathlib import Path

# Fix for protobuf compatibility issue with mediapipe
import google._upb._message
import google.protobuf.symbol_database as sym_db
import google.protobuf.message_factory as msg_factory

if not hasattr(google._upb._message.FieldDescriptor, 'label'):
    google._upb._message.FieldDescriptor.label = property(lambda self: getattr(self, '_label', None))
if not hasattr(sym_db.SymbolDatabase, 'GetPrototype'):
    sym_db.SymbolDatabase.GetPrototype = lambda self, descriptor: msg_factory.GetMessageClass(descriptor)

import mediapipe as mp
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import tensorflow as tf

# --- FEATURE EXTRACTORS (93-dim) ---

def extract_landmarks(hand_landmarks, frame_shape):
    h, w = frame_shape[:2]
    landmarks = []
    wrist = hand_landmarks.landmark[0]

    for lm in hand_landmarks.landmark:
        landmarks.extend([
            lm.x - wrist.x,
            lm.y - wrist.y,
            lm.z - wrist.z,
        ])

    mid_mcp = hand_landmarks.landmark[9]
    scale = np.sqrt(
        (mid_mcp.x - wrist.x)**2 +
        (mid_mcp.y - wrist.y)**2 +
        (mid_mcp.z - wrist.z)**2
    )
    if scale > 0:
        landmarks = [v / scale for v in landmarks]

    return np.array(landmarks, dtype=np.float32)

def extract_angles(hand_landmarks):
    lm = hand_landmarks.landmark

    def angle(a, b, c):
        ba = np.array([a.x - b.x, a.y - b.y, a.z - b.z])
        bc = np.array([c.x - b.x, c.y - b.y, c.z - b.z])
        cos_a = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        return np.degrees(np.arccos(np.clip(cos_a, -1, 1)))

    finger_joints = [
        (1, 2, 3),   (2, 3, 4),    
        (5, 6, 7),   (6, 7, 8),    
        (9, 10, 11), (10, 11, 12), 
        (13, 14, 15),(14, 15, 16), 
        (17, 18, 19),(18, 19, 20), 
    ]
    angles = [angle(lm[a], lm[b], lm[c]) for a, b, c in finger_joints]
    return np.array(angles, dtype=np.float32)

def extract_fingertip_distances(hand_lm):
    lm = hand_lm.landmark
    palm_pts = [0, 1, 5, 9, 13, 17]
    palm_x = np.mean([lm[i].x for i in palm_pts])
    palm_y = np.mean([lm[i].y for i in palm_pts])
    palm_z = np.mean([lm[i].z for i in palm_pts])

    tips = [4, 8, 12, 16, 20]
    dists = []
    for t in tips:
        d = np.sqrt(
            (lm[t].x - palm_x)**2 +
            (lm[t].y - palm_y)**2 +
            (lm[t].z - palm_z)**2
        )
        dists.append(d)

    thumb = lm[4]
    cross = []
    for t in [8, 12, 16]:
        cross.append(np.sqrt(
            (thumb.x - lm[t].x)**2 +
            (thumb.y - lm[t].y)**2 +
            (thumb.z - lm[t].z)**2
        ))

    return np.array(dists + cross, dtype=np.float32)

def extract_thumb_position(hand_lm):
    lm = hand_lm.landmark
    thumb_tip   = lm[4]
    index_mcp   = lm[5]   
    pinky_tip   = lm[20]
    pinky_mcp   = lm[17]  
    wrist       = lm[0]

    thumb_x_offset = thumb_tip.x - index_mcp.x   
    thumb_z_offset = thumb_tip.z - index_mcp.z   
    thumb_y_offset = thumb_tip.y - index_mcp.y   
    pinky_extension = pinky_mcp.y - pinky_tip.y  

    thumb_wrist_dist = np.sqrt(
        (thumb_tip.x - wrist.x)**2 +
        (thumb_tip.y - wrist.y)**2 +
        (thumb_tip.z - wrist.z)**2
    )
    return np.array([
        thumb_x_offset, thumb_y_offset, thumb_z_offset, pinky_extension, thumb_wrist_dist
    ], dtype=np.float32)

def extract_pinch_gaps(hand_lm):
    lm = hand_lm.landmark
    thumb = lm[4]
    tips  = [8, 12, 16, 20]  
    gaps = []
    for t in tips:
        gaps.append(np.sqrt(
            (thumb.x - lm[t].x)**2 +
            (thumb.y - lm[t].y)**2 +
            (thumb.z - lm[t].z)**2
        ))
    index_curve  = lm[6].y - lm[8].y   
    middle_curve = lm[10].y - lm[12].y
    ring_curve   = lm[14].y - lm[16].y
    return np.array(gaps + [index_curve, middle_curve, ring_curve], dtype=np.float32)

def get_feature_vector(hand_landmarks, frame_shape):
    lm_vec    = extract_landmarks(hand_landmarks, frame_shape)
    angle_vec = extract_angles(hand_landmarks)
    dist_vec  = extract_fingertip_distances(hand_landmarks)
    thumb_vec = extract_thumb_position(hand_landmarks)
    pinch_vec = extract_pinch_gaps(hand_landmarks)
    return np.concatenate([lm_vec, angle_vec, dist_vec, thumb_vec, pinch_vec])

# --- OVERRIDE RULES ---
def apply_disambiguation_rules(label, hand_lm):
    lm = hand_lm.landmark
    pinky_tip = lm[20]
    pinky_pip = lm[18]
    thumb_tip = lm[4]
    index_mcp = lm[5]

    pinky_extended = pinky_pip.y - pinky_tip.y > 0.04
    
    if label == 'I' and not pinky_extended:
        return 'A'
    if label == 'A' and pinky_extended:
        return 'I'
    return label

def fix_c_vs_o(label, hand_lm):
    lm = hand_lm.landmark
    thumb_tip  = lm[4]
    index_tip  = lm[8]
    
    thumb_index_gap = np.sqrt(
        (thumb_tip.x - index_tip.x)**2 +
        (thumb_tip.y - index_tip.y)**2 +
        (thumb_tip.z - index_tip.z)**2
    )

    if label == 'O' and thumb_index_gap > 0.12: return 'C'
    if label == 'C' and thumb_index_gap < 0.07: return 'O'
    return label

def check_hand_orientation(hand_lm):
    lm = hand_lm.landmark
    wrist   = lm[0]
    mid_mcp = lm[9]   

    dy = wrist.y - mid_mcp.y   
    dx = abs(wrist.x - mid_mcp.x)
    angle_deg = np.degrees(np.arctan2(dx, dy))

    if angle_deg > 40:
        return f"Tilt warning: {angle_deg:.0f} deg - face palm toward camera"
    return None

# --- MODEL LOADING ---
def load_best_model(model_dir="model"):
    log_path = Path(model_dir) / "model_log.txt"
    if log_path.exists():
        best_acc   = 0
        best_file  = None
        with open(log_path) as f:
            for line in f:
                parts = line.strip().split("|")
                if len(parts) < 5: continue
                try:
                    acc  = float(parts[1].split(":")[1].strip().replace("%",""))
                    fname = parts[4].split(":")[1].strip()
                    if acc > best_acc:
                        best_acc  = acc
                        best_file = fname
                except:
                    continue
        if best_file:
            model_path = Path(model_dir) / best_file
            print(f"Loading best model: {best_file} ({best_acc:.2f}% acc)")
            return tf.keras.models.load_model(str(model_path))

    fallback = Path(model_dir) / "asl_dense_model_BEST.h5"
    if fallback.exists():
        print(f"Loading fallback: {fallback}")
        return tf.keras.models.load_model(str(fallback))
    
    # Backward compatibility
    old = Path("asl_mediapipe_dense.h5")
    if old.exists():
        print(f"Loading old model: {old}")
        return tf.keras.models.load_model(str(old))
        
    print("No model found!")
    sys.exit(1)

def get_classes():
    p1 = Path("model/label_classes.npy")
    p2 = Path("data/label_classes.npy")
    if p1.exists(): return np.load(p1).tolist()
    if p2.exists(): return np.load(p2).tolist()
    return list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["delete", "nothing", "space"]

# --- MAIN APP ---
def main():
    model = load_best_model()
    classes = get_classes()
    
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    mp_drawing = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)
    
    history_buf = collections.deque(maxlen=15)
    
    current_word = ""
    sentence = ""
    show_sentence = True
    last_confirm_time = time.time()
    
    print("\n" + "="*50)
    print("ASL SENTENCE BUILDER STARTED")
    print("Controls:")
    print("  'c'     - Clear sentence")
    print("  'u'     - Undo last word")
    print("  's'     - Toggle sentence display")
    print("  'space' - Manual word space")
    print("  'q'     - Quit")
    print("="*50 + "\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        results = hands.process(rgb_frame)
        
        overlay = frame.copy()
        pred_label = "-"
        conf = 0.0
        
        # UI Box setup
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], 150), (30, 30, 30), -1)
        
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Orientation check
            warn = check_hand_orientation(hand_landmarks)
            if warn:
                cv2.putText(frame, warn, (10, frame.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            features = get_feature_vector(hand_landmarks, frame.shape)
            if features.shape[0] == 93:
                input_arr = np.expand_dims(features, axis=0)
                preds = model.predict(input_arr, verbose=0)[0]
                
                top_idx = np.argmax(preds)
                pred_label = classes[top_idx]
                conf = preds[top_idx]
                
                # Apply rules
                pred_label = apply_disambiguation_rules(pred_label, hand_landmarks)
                pred_label = fix_c_vs_o(pred_label, hand_landmarks)
                
                if conf > 0.65:
                    history_buf.append(pred_label)
                    
                if len(history_buf) == 15:
                    counts = collections.Counter(history_buf)
                    most_common, count = counts.most_common(1)[0]
                    if count >= 12 and (time.time() - last_confirm_time > 1.5):
                        if most_common == "space":
                            sentence += current_word + " "
                            current_word = ""
                        elif most_common == "delete":
                            current_word = current_word[:-1]
                        elif most_common != "nothing":
                            current_word += most_common
                        last_confirm_time = time.time()
                        history_buf.clear()
            else:
                cv2.putText(frame, "Model mismatch (not 93-dim)", (10, frame.shape[0] - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
        # Draw UI
        cv2.putText(overlay, f"Sign: {pred_label} ({conf*100:.0f}%)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(overlay, f"Word: {current_word}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
        
        if show_sentence:
            cv2.putText(overlay, f"Sentence: {sentence}", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            
        alpha = 0.8
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        
        cv2.imshow('ASL Sentence Builder', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            sentence = ""
            current_word = ""
            history_buf.clear()
        elif key == ord('u'):
            words = sentence.strip().split(" ")
            if len(words) > 0:
                sentence = " ".join(words[:-1]) + (" " if len(words) > 1 else "")
        elif key == ord('s'):
            show_sentence = not show_sentence
        elif key == 32: # Spacebar
            sentence += current_word + " "
            current_word = ""
            history_buf.clear()

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
