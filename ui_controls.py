import cv2
CONTROLS = "q quit | [ lighter | ] darker | a auto shade | - / + strength | m show mask"

def handle_foundation_keys(key, foundation):
    if key == ord("["): foundation.lighter()
    elif key == ord("]"): foundation.darker()
    elif key == ord("a"): foundation.auto_match()
    elif key in (ord("-"), ord("_")): foundation.strength = max(0.0, foundation.strength - 0.1)
    elif key in (ord("+"), ord("=")): foundation.strength = min(1.0, foundation.strength + 0.1)
    elif key == ord("m"): foundation.show_mask = not foundation.show_mask

def draw_foundation_info(frame, foundation, y=25):
    cv2.putText(frame, f"Foundation: {foundation.shade_name()}  strength {foundation.strength:.1f}  [{foundation.method_name()}]",
                (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, CONTROLS, (10, frame.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
